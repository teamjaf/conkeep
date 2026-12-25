"""Fast evaluation: same grid and outputs as evaluate.py, split into two phases that can run concurrently.

  --phase compress : every compressor scores each example once; masks for all ratios / decoding modes are
                     derived from those scores -> results/ctx_<set>.jsonl
  --phase read     : the reader alone (no compressors on the GPU) answers all contexts, de-duplicated
                     -> results/raw_<set>.jsonl and results/summary.csv
  --phase eff      : clean cost measurement (time + NVML energy per config) on one set -> results/efficiency.csv

evaluate.py kept all compressors and the reader on a 6 GB GPU at once, which spilled into system memory
and made reading ~20x slower; predictions are unaffected (greedy decoding).
"""
import argparse
import csv
import json
import os
import random
import time

import torch

from .compressors import (BM25Sentences, BM25Tags, ConKeepCompressor, LLMLingua2, LongLLMLingua, RandomDrop,
                          SelectiveContext, Truncate, apply_mask, budget, span_protected_mask, topk_mask)
from .evaluate import ABL_RATIOS, RATIOS, TEST_SETS, crr, gold_recall, mean
from .model import word_probs
from .reader import EnergyMeter, Reader, idle_power, score
from .tagger import tag_words
from .train import read_jsonl


def load_set(data_dir, tset, n):
    data = read_jsonl(os.path.join(data_dir, f"{tset}.jsonl"))
    random.Random(0).shuffle(data)
    return data[:n]


def configs(ckpt, seeds):
    """(method name, scorer key, span_protect, ratios) exactly as in evaluate.py."""
    out = [("truncate", "truncate", False, RATIOS), ("random", "random", False, RATIOS),
           ("bm25", "bm25", False, RATIOS), ("selective_context", "selective_context", False, RATIOS),
           ("llmlingua2", "llmlingua2", False, RATIOS), ("bm25_tags", "bm25_tags", False, RATIOS),
           ("longllmlingua", "longllmlingua", False, RATIOS)]
    for s in seeds:
        c = lambda v: os.path.join(ckpt, f"conkeep_{v}_s{s}")
        out += [(f"conkeep_base_s{s}", c("base"), False, RATIOS), (f"conkeep_full_s{s}", c("full"), True, RATIOS)]
        if os.path.exists(c("ll2")):
            out.append((f"llmlingua2_ft_s{s}", c("ll2"), False, RATIOS))
        if os.path.exists(c("ll2q")):
            out.append((f"llmlingua2_q_s{s}", c("ll2q"), False, RATIOS))
        out += [(f"abl_base+span_s{s}", c("base"), True, ABL_RATIOS), (f"abl_full-span_s{s}", c("full"), False, ABL_RATIOS),
                (f"abl_noemb_s{s}", c("noemb"), True, ABL_RATIOS), (f"abl_noweight_s{s}", c("noweight"), True, ABL_RATIOS)]
    # a checkpoint path that does not exist (e.g. ablations not trained on this machine) is skipped
    return [x for x in out if not (os.sep in x[1] and not os.path.isdir(x[1]))]


def scorer_fn(key, dev):
    """Return f(question, words) -> per-word scores, or None for the mask-only baselines."""
    if key == "selective_context":
        sc = SelectiveContext(dev)
        return lambda q, w: sc.scores(w)
    if key == "llmlingua2":
        ll = LLMLingua2(dev)
        return lambda q, w: ll.scores(w)
    if key == "longllmlingua":
        lo = LongLLMLingua(dev)
        return lambda q, w: lo.scores(q, w)
    if os.path.isdir(key):
        ck = ConKeepCompressor(key, dev)
        return lambda q, w: word_probs(ck.m, ck.tok, q, w, dev)
    return None


def compress(args):
    cfgs = configs(args.ckpt, args.seeds.split(","))
    for tset in args.sets.split(","):
        out_p = os.path.join(args.out, f"ctx_{tset}.jsonl")
        todo_cfgs, append = cfgs, False
        if os.path.exists(out_p):
            # append mode: compute only methods that are not in the file yet; existing rows are never rewritten
            have = {r["method"] for r in read_jsonl(out_p)}
            todo_cfgs, append = [c for c in cfgs if c[0] not in have], True
            if not todo_cfgs:
                print(f"skip compress {tset}", flush=True)
                continue
            print(f"append to {tset}: {[c[0] for c in todo_cfgs]}", flush=True)
        data = load_set(args.data, tset, args.n)
        spans = [tag_words(ex["words"])[1] for ex in data]
        rows = [] if append else [dict(method="full", ratio=1.0, id=ex["id"], ctx=" ".join(ex["words"]),
                                       crr=crr(ex, [True] * len(ex["words"])), rec=1.0, kept=1.0) for ex in data]
        cost = {("full", 1.0): (0.0, 0.0)}
        by_key = {}
        for name, key, span, ratios in todo_cfgs:
            by_key.setdefault(key, []).append((name, span, ratios))
        for key, uses in by_key.items():
            fn = scorer_fn(key, "cuda")
            if fn is None:  # truncate / random / bm25: mask directly
                comp = {"truncate": Truncate(), "random": RandomDrop(0), "bm25": BM25Sentences(),
                        "bm25_tags": BM25Tags()}[key]
                for name, _, ratios in uses:
                    for r in ratios:
                        t0 = time.perf_counter()
                        masks = [comp(ex["question"], ex["words"], r) for ex in data]
                        cost[(name, r)] = ((time.perf_counter() - t0) / len(data) * 1000, 0.0)
                        rows += emit(name, r, data, masks)
                continue
            t0 = time.perf_counter()
            with EnergyMeter() as em:
                scores = [fn(ex["question"], ex["words"]) for ex in data]
            torch.cuda.synchronize()
            score_ms, score_J = (time.perf_counter() - t0) / len(data) * 1000, em.joules / len(data)
            for name, span, ratios in uses:
                for r in ratios:
                    t0 = time.perf_counter()
                    masks = [span_protected_mask(p, sp, budget(len(p), r)) if span else topk_mask(p, budget(len(p), r))
                             for p, sp in zip(scores, spans)]
                    cost[(name, r)] = (score_ms + (time.perf_counter() - t0) / len(data) * 1000, score_J)
                    rows += emit(name, r, data, masks)
            del fn
            torch.cuda.empty_cache()
            print(f"compress {tset:22s} {os.path.basename(key):22s} {score_ms:.1f}ms/ex", flush=True)
        for r in rows:
            r["comp_ms"], r["comp_J"] = cost[(r["method"], r["ratio"])]
        old = open(out_p, encoding="utf-8").read() if append else ""
        with open(out_p + ".tmp", "w", encoding="utf-8") as f:
            f.write(old)
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(out_p + ".tmp", out_p)


def emit(name, r, data, masks):
    return [dict(method=name, ratio=r, id=ex["id"], ctx=apply_mask(ex["words"], m), crr=crr(ex, m),
                 rec=gold_recall(ex, m), kept=sum(m) / len(m)) for ex, m in zip(data, masks)]


def read(args):
    # cap PyTorch below the card size so it raises OOM instead of spilling into shared host memory
    torch.cuda.set_per_process_memory_fraction(0.85)
    reader = Reader(args.reader, "cuda")
    summary = []
    for tset in args.sets.split(","):
        ctx_p = os.path.join(args.out, f"ctx_{tset}.jsonl")
        while not os.path.exists(ctx_p):
            time.sleep(10)
        exs = {e["id"]: e for e in load_set(args.data, tset, args.n)}
        rows = read_jsonl(ctx_p)
        # reuse predictions of an earlier (interrupted) run for identical (method, ratio, id, ctx)
        cache = {}
        reuse_p = os.path.join(args.out, f"partial_raw_{tset}.jsonl")
        if os.path.exists(reuse_p):
            for r in read_jsonl(reuse_p):
                cache[(exs[r["id"]]["question"], r["ctx"])] = (r["pred"], r["ntok"])
        # predictions saved by an earlier run of this phase (progress is kept across restarts)
        prog_p = os.path.join(args.out, f"readcache_{tset}.jsonl")
        if os.path.exists(prog_p):
            for r in read_jsonl(prog_p):
                cache[(r["q"], r["ctx"])] = (r["pred"], r["ntok"])
        todo = sorted({(exs[r["id"]]["question"], r["ctx"]) for r in rows} - set(cache), key=lambda x: len(x[1]))
        print(f"read {tset}: {len(rows)} rows, {len(todo)} unique new prompts", flush=True)
        t0 = time.perf_counter()
        for i in range(0, len(todo), 1024):
            chunk = todo[i:i + 1024]
            bs = 16 if len(chunk[-1][1].split()) > 120 else args.bs
            while True:
                try:
                    preds, ntok = reader.answer([c for _, c in chunk], [q for q, _ in chunk], bs=bs)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    print(f"  OOM -> bs {bs}", flush=True)
            # release cached blocks: on Windows, reserved memory beyond the 6 GB card silently spills to host RAM
            torch.cuda.empty_cache()
            cache.update({k: (p, n) for k, p, n in zip(chunk, preds, ntok)})
            with open(prog_p, "a", encoding="utf-8") as f:
                for (q, c), p, n in zip(chunk, preds, ntok):
                    f.write(json.dumps(dict(q=q, ctx=c, pred=p, ntok=n)) + "\n")
            print(f"  {tset} {min(i + 1024, len(todo))}/{len(todo)} ({time.perf_counter() - t0:.0f}s)", flush=True)
        groups = {}
        with open(os.path.join(args.out, f"raw_{tset}.jsonl"), "w", encoding="utf-8") as raw:
            for r in rows:
                ex = exs[r["id"]]
                p, nt = cache[(ex["question"], r["ctx"])]
                a, f1 = score(p, ex)
                raw.write(json.dumps(dict(set=tset, method=r["method"], ratio=r["ratio"], id=r["id"], kind=ex["kind"],
                                          pred=p, acc=a, crr=r["crr"], ntok=nt, ctx=r["ctx"])) + "\n")
                groups.setdefault((r["method"], r["ratio"]), []).append((ex, a, f1, r, nt))
        for (m, ratio), g in groups.items():
            row = dict(set=tset, method=m, ratio=ratio, n=len(g), acc=mean([x[1] for x in g]),
                       f1=mean([x[2] for x in g]), crr=mean([x[3]["crr"] for x in g]),
                       gold_recall=mean([x[3]["rec"] for x in g]), kept=mean([x[3]["kept"] for x in g]),
                       prompt_tokens=mean([x[4] for x in g]), comp_ms=g[0][3]["comp_ms"], comp_J=g[0][3]["comp_J"],
                       read_ms=float("nan"), read_J=float("nan"), prefill_ms=float("nan"))
            for k in sorted({x[0]["kind"] for x in g}):
                row[f"acc_{k}"] = mean([x[1] for x in g if x[0]["kind"] == k])
            summary.append(row)
            if ratio == 0.2 or m == "full":
                print(f"{tset:22s} {m:22s} r={ratio:.2f} acc={row['acc']:.3f} crr={row['crr']:.3f}", flush=True)
        write_summary(os.path.join(args.out, "summary.csv"), summary)


def write_summary(path, rows):
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("acc_"), k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def eff(args):
    """Per-query compression and reading cost (time, NVML energy) at batch size 32, reader and one
    compressor on the GPU at a time."""
    data = load_set(args.data, args.eff_set, args.eff_n)
    main = [("truncate", Truncate(), False), ("random", RandomDrop(0), False), ("bm25", BM25Sentences(), False),
            ("selective_context", "selective_context", False), ("llmlingua2", "llmlingua2", False),
            ("llmlingua2_ft_s0", os.path.join(args.ckpt, "conkeep_ll2_s0"), False),
            ("conkeep_base_s0", os.path.join(args.ckpt, "conkeep_base_s0"), False),
            ("conkeep_full_s0", os.path.join(args.ckpt, "conkeep_full_s0"), True)]
    reader = Reader(args.reader, "cuda")
    qs = [ex["question"] for ex in data]
    out = []

    def measure(name, r, masks, comp_ms, comp_J):
        ctxs = [apply_mask(ex["words"], m) for ex, m in zip(data, masks)]
        reader.answer(ctxs[:32], qs[:32], bs=32)  # warm-up for this shape range
        t0 = time.perf_counter()
        with EnergyMeter() as em:
            _, ntok = reader.answer(ctxs, qs, bs=32)
        out.append(dict(set=args.eff_set, method=name, ratio=r, comp_ms=comp_ms, comp_J=comp_J,
                        read_ms=(time.perf_counter() - t0) / len(data) * 1000, read_J=em.joules / len(data),
                        prompt_tokens=mean(ntok)))
        print(f"eff {name:22s} r={r:.2f} comp={comp_ms:.1f}ms/{comp_J:.3f}J read={out[-1]['read_ms']:.1f}ms/"
              f"{out[-1]['read_J']:.2f}J", flush=True)

    measure("full", 1.0, [[True] * len(ex["words"]) for ex in data], 0.0, 0.0)
    for name, comp, span in main:
        if isinstance(comp, str):
            comp = ConKeepCompressor(comp, "cuda", span_protect=span) if os.path.isdir(comp) else \
                (SelectiveContext("cuda") if comp == "selective_context" else LLMLingua2("cuda"))
        for r in RATIOS:
            t0 = time.perf_counter()
            with EnergyMeter() as em:
                masks = [comp(ex["question"], ex["words"], r) for ex in data]
            torch.cuda.synchronize()
            measure(name, r, masks, (time.perf_counter() - t0) / len(data) * 1000, em.joules / len(data))
        del comp
        torch.cuda.empty_cache()
    write_summary(os.path.join(args.out, "efficiency.csv"), out)


def eff2(args):
    """Energy study at one keep ratio over several test sets (same population as the accuracy numbers).

    Per method: compressor time/energy on the GPU and single-query time on the CPU; reader time, energy and
    peak memory at batch 32 in data order, batch 32 sorted by prompt length (less padding), and batch 1;
    a prefill-only pass at batch 1 (prefill vs. decode split). Energy is reported in total and above the
    GPU's idle power, measured once before the runs."""
    sets, r = args.eff_sets.split(","), args.eff_ratio
    data = [ex for s in sets for ex in load_set(args.data, s, args.eff_n)]
    ck = lambda v: os.path.join(args.ckpt, f"conkeep_{v}_s0")
    methods = [("full", None, False), ("truncate", Truncate(), False), ("random", RandomDrop(0), False),
               ("bm25", BM25Sentences(), False), ("bm25_tags", BM25Tags(), False),
               ("selective_context", "selective_context", False), ("llmlingua2", "llmlingua2", False),
               ("longllmlingua", "longllmlingua", False), ("llmlingua2_ft_s0", ck("ll2"), False),
               ("llmlingua2_q_s0", ck("ll2q"), False), ("conkeep_base_s0", ck("base"), False),
               ("conkeep_full_s0", ck("full"), True)]
    methods = [m for m in methods if not (isinstance(m[1], str) and os.sep in m[1] and not os.path.isdir(m[1]))]

    def build(spec, span, dev):
        if not isinstance(spec, str):
            return spec
        if os.path.isdir(spec):
            return ConKeepCompressor(spec, dev, span_protect=span)
        return {"selective_context": SelectiveContext, "llmlingua2": LLMLingua2, "longllmlingua": LongLLMLingua}[spec](dev)

    p_idle = idle_power(15)
    print(f"idle power {p_idle:.1f} W", flush=True)
    reader = Reader(args.reader, "cuda")
    qs = [ex["question"] for ex in data]
    n = len(data)
    out_p = os.path.join(args.out, args.eff_out)
    rows = []
    cpu_idx = list(range(0, n, max(1, n // 100)))[:100]
    for name, spec, span in methods:
        row = dict(sets="+".join(sets), method=name, ratio=1.0 if spec is None else r, n=n, idle_W=p_idle)
        if spec is None:
            masks = [[True] * len(ex["words"]) for ex in data]
            row.update(comp_ms=0.0, comp_J=0.0, comp_Jdyn=0.0, comp_cpu_ms=0.0)
        else:
            comp = build(spec, span, "cuda")
            for ex in data[:8]:  # warm-up
                comp(ex["question"], ex["words"], r)
            with EnergyMeter() as em:
                masks = [comp(ex["question"], ex["words"], r) for ex in data]
            row.update(comp_ms=em.seconds / n * 1000, comp_J=em.joules / n,
                       comp_Jdyn=(em.joules - p_idle * em.seconds) / n)
            del comp
            torch.cuda.empty_cache()
            row["comp_cpu_ms"] = float("nan")
            if isinstance(spec, str):  # learned compressors: single-query latency on the CPU
                torch.set_num_threads(args.cpu_threads)
                comp = build(spec, span, "cpu")
                for i in cpu_idx[:3]:
                    comp(data[i]["question"], data[i]["words"], r)
                t0 = time.perf_counter()
                for i in cpu_idx:
                    comp(data[i]["question"], data[i]["words"], r)
                row["comp_cpu_ms"] = (time.perf_counter() - t0) / len(cpu_idx) * 1000
                del comp
        ctxs = [apply_mask(ex["words"], m) for ex, m in zip(data, masks)]
        lens = [len(reader.tok(reader.prompt(c, q))["input_ids"]) for c, q in zip(ctxs, qs)]
        row["prompt_tokens"] = mean(lens)
        for mode, bs, order in (("bs32", 32, list(range(n))),
                                ("bs32sorted", 32, sorted(range(n), key=lambda i: lens[i])),
                                ("bs1", 1, list(range(n)))):
            reader.answer([ctxs[i] for i in order[:2 * bs]], [qs[i] for i in order[:2 * bs]], bs=bs)  # warm-up
            torch.cuda.reset_peak_memory_stats()
            with EnergyMeter() as em:
                reader.answer([ctxs[i] for i in order], [qs[i] for i in order], bs=bs)
            row.update({f"read_ms_{mode}": em.seconds / n * 1000, f"read_J_{mode}": em.joules / n,
                        f"read_Jdyn_{mode}": (em.joules - p_idle * em.seconds) / n,
                        f"peak_GB_{mode}": torch.cuda.max_memory_allocated() / 1e9})
            torch.cuda.empty_cache()
        with torch.no_grad(), EnergyMeter() as em:  # prefill only (one forward pass over the prompt), batch 1
            for c, q in zip(ctxs, qs):
                reader.m(**reader.tok([reader.prompt(c, q)], return_tensors="pt").to("cuda"))
        row.update(prefill_ms_bs1=em.seconds / n * 1000, prefill_J_bs1=em.joules / n)
        rows.append(row)
        write_summary(out_p, rows)
        print(f"eff2 {name:20s} tok={row['prompt_tokens']:.0f} comp={row['comp_ms']:.1f}ms/{row['comp_J']:.3f}J "
              f"cpu={row['comp_cpu_ms']:.1f}ms | J/q bs32={row['read_J_bs32']:.2f} sorted={row['read_J_bs32sorted']:.2f} "
              f"bs1={row['read_J_bs1']:.2f} prefill={row['prefill_J_bs1']:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["compress", "read", "eff", "eff2"], required=True)
    ap.add_argument("--eff_sets", default=",".join(TEST_SETS))
    ap.add_argument("--eff_ratio", type=float, default=0.2)
    ap.add_argument("--eff_out", default="efficiency_v100.csv")
    ap.add_argument("--cpu_threads", type=int, default=8)
    ap.add_argument("--data", default="../data")
    ap.add_argument("--ckpt", default="../checkpoints")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--reader", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--sets", default=",".join(TEST_SETS))
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--eff_set", default="squad_test_constraint")
    ap.add_argument("--eff_n", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"compress": compress, "read": read, "eff": eff, "eff2": eff2}[args.phase](args)


if __name__ == "__main__":
    main()
