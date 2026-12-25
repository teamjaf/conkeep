"""Reader-free evaluation: constraint retention (CRR) and gold-word recall of compressors.

python -m ccc.intrinsic --ckpts conkeep_base_s0,conkeep_full_s0 [--baselines]
"""
import argparse
import csv
import os

from .compressors import BM25Sentences, ConKeepCompressor, LLMLingua2, SelectiveContext
from .evaluate import TEST_SETS, crr, gold_recall, mean
from .train import read_jsonl


def run(comps, data_dir, ratios, n):
    rows = []
    for tset in TEST_SETS:
        data = read_jsonl(os.path.join(data_dir, f"{tset}.jsonl"))[:n]
        for name, c, span in comps:
            for r in ratios:
                if span is not None:
                    c.span_protect = span
                masks = [c(ex["question"], ex["words"], r) for ex in data]
                rows.append(dict(set=tset, method=name, ratio=r,
                                 crr=mean([crr(e, m) for e, m in zip(data, masks)]),
                                 gold_recall=mean([gold_recall(e, m) for e, m in zip(data, masks)])))
                print(f"{tset:22s} {name:28s} r={r:.2f} crr={rows[-1]['crr']:.3f} recall={rows[-1]['gold_recall']:.3f}",
                      flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="conkeep_base_s0,conkeep_full_s0")
    ap.add_argument("--ckpt_dir", default="../checkpoints")
    ap.add_argument("--data", default="../data")
    ap.add_argument("--ratios", default="0.1,0.2,0.33")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--out", default="../results/intrinsic.csv")
    args = ap.parse_args()
    dev = "cuda"
    comps = []
    if args.baselines:
        comps += [("bm25", BM25Sentences(), None), ("selective_context", SelectiveContext(dev), None),
                  ("llmlingua2", LLMLingua2(dev), None)]
    for ck in args.ckpts.split(","):
        c = ConKeepCompressor(os.path.join(args.ckpt_dir, ck), dev)
        comps += [(ck + "+span", c, True), (ck + "-span", c, False)]
    rows = run(comps, args.data, [float(r) for r in args.ratios.split(",")], args.n)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
