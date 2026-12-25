"""Train a ConKeep variant.

Variants
  base      : no constraint-type embeddings, unweighted BCE (LLMLingua-2-style, query-aware)
  full      : constraint-type embeddings + constraint-weighted BCE (lambda)
  noemb     : weighted BCE only
  noweight  : type embeddings only
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from .model import BACKBONE, ConKeep, collate, encode, load_tokenizer

VARIANTS = {
    "base": dict(use_type_emb=False, weighted=False),
    "full": dict(use_type_emb=True, weighted=True),
    "noemb": dict(use_type_emb=False, weighted=True),
    "noweight": dict(use_type_emb=True, weighted=False),
    # LLMLingua-2 recipe (question-blind mBERT-base classifier, unweighted BCE) retrained on our data
    "ll2": dict(use_type_emb=False, weighted=False, query_aware=False,
                backbone="google-bert/bert-base-multilingual-cased"),
    # same recipe but the question is prepended (question-aware LLMLingua-2), to separate question access
    # from model size and the constraint-aware parts
    "ll2q": dict(use_type_emb=False, weighted=False, query_aware=True,
                 backbone="google-bert/bert-base-multilingual-cased"),
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def featurize(tok, rows, query_aware=True):
    feats = []
    for r in rows:
        feats += encode(tok, r["question"], r["words"], r["labels"], query_aware=query_aware)
    return feats


def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for b in loader:
            logits = model(**{k: b[k].to(device) for k in ("input_ids", "attention_mask", "token_type_ids", "ctags")})
            m = b["labels"] >= 0
            ys += b["labels"][m].tolist()
            ps += torch.sigmoid(logits.float()).cpu()[m].tolist()
    model.train()
    return roc_auc_score(ys, ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = bs * accum)")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 (ELECTRA-small), 3e-5 for ll2")
    ap.add_argument("--data", default="../data")
    ap.add_argument("--train_files", default="syn_train,squad_train")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    v = VARIANTS[args.variant]
    if args.lr is None:
        args.lr = 3e-5 if args.variant in ("ll2", "ll2q") else 1e-4
    out = args.out or f"../checkpoints/conkeep_{args.variant}_s{args.seed}"
    qa = v.get("query_aware", True)
    backbone = v.get("backbone", BACKBONE)
    tok = load_tokenizer(backbone)

    train_rows = []
    for name in args.train_files.split(","):
        train_rows += read_jsonl(os.path.join(args.data, f"{name}.jsonl"))
    dev_rows = read_jsonl(os.path.join(args.data, "syn_dev.jsonl"))
    tr = featurize(tok, train_rows, qa)
    dv = featurize(tok, dev_rows, qa)
    col = lambda b: collate(b, tok.pad_token_id)
    tl = DataLoader(tr, batch_size=args.bs // args.accum, shuffle=True, collate_fn=col)
    dl = DataLoader(dv, batch_size=64, collate_fn=col)

    model = ConKeep(backbone=backbone, use_type_emb=v["use_type_emb"], query_aware=qa).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(tl) // args.accum * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    lam = args.lam if v["weighted"] else 1.0
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"variant={args.variant} lam={lam} params={n_params/1e6:.1f}M train_feats={len(tr)} steps={steps}")

    t0 = time.time()
    log = []
    for ep in range(args.epochs):
        tot, cnt = 0.0, 0
        for it, b in enumerate(tl):
            b = {k: t.to(device) for k, t in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(b["input_ids"], b["attention_mask"], b["token_type_ids"], b["ctags"])
            m = b["labels"] >= 0
            y = b["labels"].clamp(min=0).float()
            w = torch.where(b["ctags"] > 0, lam, 1.0) * m
            loss = (bce(logits.float(), y) * w).sum() / w.sum()
            (loss / args.accum).backward()
            tot += loss.item(); cnt += 1
            if (it + 1) % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        auc = evaluate(model, dl, device)
        log.append(dict(epoch=ep, loss=tot / cnt, dev_auc=auc))
        print(f"epoch {ep} loss {tot/cnt:.4f} dev_auc {auc:.4f} ({time.time()-t0:.0f}s)")
    model.save(out)
    with open(os.path.join(out, "train_log.json"), "w") as f:
        json.dump(dict(args=vars(args), params=n_params, log=log, train_seconds=time.time() - t0), f, indent=1)


if __name__ == "__main__":
    main()
