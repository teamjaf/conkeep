"""Re-answer the compressed contexts saved by evaluate.py with a different (larger) reader.

The compressors are not re-run: every method is read from results/raw_<set>.jsonl, so all readers see
exactly the same compressed text.

python -m ccc.reread --reader Qwen/Qwen2.5-7B-Instruct --bits 4 --tag qwen7b
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

import torch

from .evaluate import TEST_SETS, mean
from .reader import Reader, score
from .train import read_jsonl

DEFAULT_METHODS = r"^(full|bm25|selective_context|llmlingua2|llmlingua2_ft_s0|conkeep_base_s\d|conkeep_full_s\d)$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--cpu_embed", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--methods", default=DEFAULT_METHODS)
    ap.add_argument("--ratios", default="0.1,0.2,1.0")
    ap.add_argument("--sets", default=",".join(TEST_SETS))
    ap.add_argument("--data", default="../data")
    ap.add_argument("--res", default="../results")
    args = ap.parse_args()
    ratios = {float(r) for r in args.ratios.split(",")}
    pat = re.compile(args.methods)
    out_dir = os.path.join(args.res, f"reader_{args.tag}")
    os.makedirs(out_dir, exist_ok=True)
    reader = Reader(args.reader, "cuda", bits=args.bits, cpu_embed=args.cpu_embed)
    # merge mode: keep (method, ratio) groups read earlier into this folder and read only the new ones
    sum_p = os.path.join(out_dir, "summary.csv")
    rows_out = list(csv.DictReader(open(sum_p))) if os.path.exists(sum_p) else []
    for tset in args.sets.split(","):
        exs = {e["id"]: e for e in read_jsonl(os.path.join(args.data, f"{tset}.jsonl"))}
        raw_p = os.path.join(out_dir, f"raw_{tset}.jsonl")
        done = {(r["method"], r["ratio"]) for r in read_jsonl(raw_p)} if os.path.exists(raw_p) else set()
        groups = defaultdict(list)
        for r in read_jsonl(os.path.join(args.res, f"raw_{tset}.jsonl")):
            if pat.match(r["method"]) and r["ratio"] in ratios and (r["method"], r["ratio"]) not in done:
                groups[(r["method"], r["ratio"])].append(r)
        with open(raw_p, "a", encoding="utf-8") as raw:
            for (method, ratio), rs in sorted(groups.items()):
                preds, _ = reader.answer([r["ctx"] for r in rs], [exs[r["id"]]["question"] for r in rs], bs=args.bs)
                torch.cuda.empty_cache()
                accs = []
                for r, p in zip(rs, preds):
                    a, _ = score(p, exs[r["id"]])
                    accs.append(a)
                    raw.write(json.dumps(dict(set=tset, method=method, ratio=ratio, id=r["id"], kind=r["kind"],
                                              pred=p, acc=a, crr=r["crr"])) + "\n")
                rows_out.append(dict(set=tset, method=method, ratio=ratio, n=len(rs), acc=mean(accs),
                                     crr=mean([r["crr"] for r in rs])))
                print(f"{args.tag} {tset:22s} {method:22s} r={ratio:.2f} acc={rows_out[-1]['acc']:.3f}", flush=True)
                raw.flush()
                with open(sum_p, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["set", "method", "ratio", "n", "acc", "crr"])
                    w.writeheader()
                    w.writerows(rows_out)


if __name__ == "__main__":
    main()
