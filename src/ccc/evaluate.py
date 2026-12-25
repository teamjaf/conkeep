"""Full evaluation grid: compressors x keep-ratios x test sets, with an LLM reader.

Writes results/raw_<set>.jsonl (per-example) and results/summary.csv.
"""
import argparse
import csv
import json
import os
import random
import statistics
import time

import torch

from .compressors import (BM25Sentences, ConKeepCompressor, LLMLingua2, RandomDrop, SelectiveContext, Truncate,
                          apply_mask)
from .reader import EnergyMeter, Reader, score
from .tagger import tag_words
from .train import read_jsonl

TEST_SETS = ["syn_test_id", "syn_test_ood", "squad_test_constraint", "condaqa_test"]
RATIOS = [0.1, 0.2, 0.33, 0.5]
ABL_RATIOS = [0.1, 0.2]


def crr(ex, keep):
    """Constraint retention rate: share of gold-needed constraint words that were kept.
    For CondaQA the needed constraint is the annotated negation cue."""
    if "cue_idx" in ex:
        return sum(keep[i] for i in ex["cue_idx"]) / len(ex["cue_idx"])
    tags, _ = tag_words(ex["words"])
    idx = [i for i, (t, l) in enumerate(zip(tags, ex["labels"])) if t > 0 and l == 1]
    return None if not idx else sum(keep[i] for i in idx) / len(idx)


def gold_recall(ex, keep):
    idx = [i for i, l in enumerate(ex["labels"]) if l == 1]
    return None if not idx else sum(keep[i] for i in idx) / len(idx)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--ckpt", default="../checkpoints")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--reader", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--sets", default=",".join(TEST_SETS))
    ap.add_argument("--quick", action="store_true", help="skip ablations")
    ap.add_argument("--resume", action="store_true", help="skip test sets already in summary.csv")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"

    # ---- compressors: (name, obj, ratios)
    comps = [("truncate", Truncate(), RATIOS), ("random", RandomDrop(0), RATIOS), ("bm25", BM25Sentences(), RATIOS),
             ("selective_context", SelectiveContext(dev), RATIOS), ("llmlingua2", LLMLingua2(dev), RATIOS)]
    for s in args.seeds.split(","):
        c = lambda v: os.path.join(args.ckpt, f"conkeep_{v}_s{s}")
        comps += [(f"conkeep_base_s{s}", ConKeepCompressor(c("base"), dev, span_protect=False), RATIOS),
                  (f"conkeep_full_s{s}", ConKeepCompressor(c("full"), dev, span_protect=True), RATIOS)]
        if os.path.exists(c("ll2")):
            comps.append((f"llmlingua2_ft_s{s}", ConKeepCompressor(c("ll2"), dev, span_protect=False), RATIOS))
        if not args.quick:
            comps += [(f"abl_base+span_s{s}", ConKeepCompressor(c("base"), dev, span_protect=True), ABL_RATIOS),
                      (f"abl_full-span_s{s}", ConKeepCompressor(c("full"), dev, span_protect=False), ABL_RATIOS),
                      (f"abl_noemb_s{s}", ConKeepCompressor(c("noemb"), dev, span_protect=True), ABL_RATIOS),
                      (f"abl_noweight_s{s}", ConKeepCompressor(c("noweight"), dev, span_protect=True), ABL_RATIOS)]

    reader = Reader(args.reader, dev)
    rows_out = []
    summary = os.path.join(args.out, "summary.csv")
    if args.resume and os.path.exists(summary):
        with open(summary, newline="") as f:
            rows_out = [{k: (v if k in ("set", "method") else float(v) if v else float("nan")) for k, v in r.items()}
                        for r in csv.DictReader(f)]
    done = {r["set"] for r in rows_out}
    for tset in args.sets.split(","):
        if tset in done:
            print(f"skip {tset} (already in summary.csv)")
            continue
        data = read_jsonl(os.path.join(args.data, f"{tset}.jsonl"))
        random.Random(0).shuffle(data)
        data = data[:args.n]
        configs = [("full", None, 1.0)] + [(n, c, r) for n, c, rs in comps for r in rs]
        raw = open(os.path.join(args.out, f"raw_{tset}.jsonl"), "w", encoding="utf-8")
        for name, comp, ratio in configs:
            # --- compress
            t0 = time.perf_counter()
            with EnergyMeter() as em_c:
                masks = [[True] * len(ex["words"]) if comp is None else comp(ex["question"], ex["words"], ratio)
                         for ex in data]
            torch.cuda.synchronize()
            comp_ms = (time.perf_counter() - t0) / len(data) * 1000
            ctxs = [apply_mask(ex["words"], m) for ex, m in zip(data, masks)]
            # --- read
            t0 = time.perf_counter()
            with EnergyMeter() as em_r:
                preds, ntok = reader.answer(ctxs, [ex["question"] for ex in data])
            read_ms = (time.perf_counter() - t0) / len(data) * 1000
            pre_ms = statistics.fmean(reader.prefill_latency(c, ex["question"], reps=2)
                                      for c, ex in list(zip(ctxs, data))[:20])
            accs, f1s, crrs, recs, kept = [], [], [], [], []
            for ex, m, p, nt, c in zip(data, masks, preds, ntok, ctxs):
                a, f = score(p, ex)
                accs.append(a); f1s.append(f)
                crrs.append(crr(ex, m)); recs.append(gold_recall(ex, m))
                kept.append(sum(m) / len(m))
                raw.write(json.dumps(dict(set=tset, method=name, ratio=ratio, id=ex["id"], kind=ex["kind"],
                                          pred=p, acc=a, crr=crrs[-1], ntok=nt, ctx=c)) + "\n")
            row = dict(set=tset, method=name, ratio=ratio, n=len(data), acc=mean(accs), f1=mean(f1s),
                       crr=mean(crrs), gold_recall=mean(recs), kept=mean(kept),
                       prompt_tokens=mean(ntok), comp_ms=comp_ms, read_ms=read_ms, prefill_ms=pre_ms,
                       comp_J=em_c.joules / len(data), read_J=em_r.joules / len(data))
            # per-kind accuracy
            for k in sorted({ex["kind"] for ex in data}):
                row[f"acc_{k}"] = mean([a for a, ex in zip(accs, data) if ex["kind"] == k])
            rows_out.append(row)
            print(f"{tset:22s} {name:22s} r={ratio:.2f} acc={row['acc']:.3f} crr={row['crr']:.3f} "
                  f"kept={row['kept']:.2f} tok={row['prompt_tokens']:.0f} comp={comp_ms:.1f}ms "
                  f"readJ={row['read_J']:.2f}", flush=True)
        raw.close()
        keys = sorted({k for r in rows_out for k in r}, key=lambda k: (k.startswith("acc_"), k))
        with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_out)


if __name__ == "__main__":
    main()
