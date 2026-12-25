"""Constraint-level (structural) preservation metrics, computed from saved compressed contexts.

CRR (word level) asks whether the needed constraint *words* survive. The metrics here ask
whether a needed constraint survives *as a unit together with what it applies to*:

  CPI  (Constraint Preservation Index): for every needed constraint c (a tagger span that
        contains gold-labelled words; for CondaQA the span holding the annotated cue),
        CPI_c = 1[every word of c is kept] * (kept share of c's scope),
        where the scope is the gold-labelled words outside c in the same sentence.
        CPI is the mean of CPI_c over constraints, then over questions.
  CPI-strict: the same but the scope must be kept in full (0/1).
  ICS  (irrelevant constraint survival): share of tagged spans with no gold word that are
        kept in full; such spans (e.g. the contrast rule) can mislead the reader.

Keep masks are rebuilt by aligning the compressed text (kept words joined by spaces, in
order) with the original words; the alignment is checked against the stored CRR.

Usage: python -m ccc.structural  (from the repo root with PYTHONPATH=src, writes results/structural.csv)
"""
import ast
import csv
import json
import re
import statistics
from collections import defaultdict

from .tagger import tag_words

SETS = ["syn_test_id", "syn_test_ood", "squad_test_constraint", "condaqa_test"]
_end = re.compile(r"[.?!][\"')\]]*$")


def _list(x):
    return x if isinstance(x, list) else ast.literal_eval(x)


def align(words, ctx):
    """Keep mask such that the kept words, in order, spell ctx. Among all alignments,
    prefer the one with the fewest kept runs (compressors keep contiguous chunks)."""
    kept = ctx.split(" ") if ctx else []
    n, m = len(words), len(kept)
    # fast path: greedy from the left and from the right agree -> alignment is unique enough
    def greedy(ws, ks):
        mask, j = [0] * len(ws), 0
        for i, w in enumerate(ws):
            if j < len(ks) and w == ks[j]:
                mask[i] = 1
                j += 1
        return mask if j == len(ks) else None
    left = greedy(words, kept)
    right = greedy(words[::-1], kept[::-1])
    right = right[::-1] if right is not None else None
    if left is not None and left == right:
        return left
    # DP over (i words, j kept, last word kept?) minimising the number of runs
    INF = 10 ** 9
    dp = [[[INF, INF] for _ in range(m + 1)] for _ in range(n + 1)]
    dp[0][0][0] = 0
    for i in range(n):
        for j in range(m + 1):
            for s in (0, 1):
                c = dp[i][j][s]
                if c >= INF:
                    continue
                if dp[i + 1][j][0] > c:
                    dp[i + 1][j][0] = c
                if j < m and words[i] == kept[j]:
                    nc = c + (0 if s else 1)
                    if dp[i + 1][j + 1][1] > nc:
                        dp[i + 1][j + 1][1] = nc
    if min(dp[n][m]) >= INF:
        return left
    mask, j = [0] * n, m
    s = 0 if dp[n][m][0] <= dp[n][m][1] else 1
    for i in range(n, 0, -1):
        cur = dp[i][j][s]
        if s == 1:  # word i-1 kept; came from (i-1, j-1, s') with cost cur - (0 if s' else 1)
            mask[i - 1] = 1
            j -= 1
            s = 1 if dp[i - 1][j][1] == cur else 0
        else:       # word i-1 dropped; came from (i-1, j, s') with the same cost
            s = 0 if dp[i - 1][j][0] == cur else 1
    return mask


def sentence_ids(words):
    sid, out = 0, []
    for w in words:
        out.append(sid)
        if _end.search(w):
            sid += 1
    return out


def word_crr(ex, keep):
    """Word-level CRR exactly as in evaluate.crr."""
    if "cue_idx" in ex:
        return sum(keep[i] for i in ex["cue_idx"]) / len(ex["cue_idx"])
    tags, _ = tag_words(ex["words"])
    idx = [i for i, (t, l) in enumerate(zip(tags, ex["labels"])) if t > 0 and l == 1]
    return sum(keep[i] for i in idx) / len(idx) if idx else float("nan")


def example_metrics(ex, keep):
    words, labels = ex["words"], ex["labels"]
    tags, spans = tag_words(words)
    sid = sentence_ids(words)
    gold = {i for i, l in enumerate(labels) if l == 1}
    if "cue_idx" in ex:
        cues = ex["cue_idx"]
        need = []
        for c in cues:
            hit = [(a, b) for a, b, _ in spans if a <= c < b]
            need.append(hit[0] if hit else (c, c + 1))
    else:
        need = [(a, b) for a, b, _ in spans if any(i in gold for i in range(a, b))]
    need = sorted(set(need))
    other = [(a, b) for a, b, _ in spans if (a, b) not in need and not any(i in gold for i in range(a, b))]
    cpi, strict = [], []
    for a, b in need:
        full = all(keep[i] for i in range(a, b))
        scope = [i for i in gold if not (a <= i < b) and sid[i] == sid[a]]
        rec = 1.0 if not scope else sum(keep[i] for i in scope) / len(scope)
        cpi.append(rec if full else 0.0)
        strict.append(1.0 if full and rec == 1.0 else 0.0)
    ics = [1.0 if all(keep[i] for i in range(a, b)) else 0.0 for a, b in other]
    m = lambda xs: statistics.fmean(xs) if xs else None
    return m(cpi), m(strict), m(ics)


def main():
    rows = []
    for s in SETS:
        exs = {}
        for line in open(f"data/{s}.jsonl"):
            e = json.loads(line)
            e["words"], e["labels"] = _list(e["words"]), _list(e["labels"])
            if "cue_idx" in e:
                e["cue_idx"] = _list(e["cue_idx"])
            exs[e["id"]] = e
        acc = defaultdict(lambda: defaultdict(list))
        bad = 0
        for line in open(f"results/ctx_{s}.jsonl"):
            d = json.loads(line)
            ex = exs[d["id"]]
            keep = align(ex["words"], d["ctx"])
            # sanity check against the stored word-level CRR
            if d["crr"] is not None and abs(word_crr(ex, keep) - float(d["crr"])) > 1e-6:
                bad += 1
            vals = example_metrics(ex, keep)
            key = (d["method"], float(d["ratio"]))
            for name, v in zip(("cpi", "cpi_strict", "ics"), vals):
                if v is not None:
                    acc[key][name].append(v)
            if d["crr"] is not None:
                acc[key]["crr"].append(float(d["crr"]))
        for (meth, r), dd in acc.items():
            rows.append(dict(set=s, method=meth, ratio=r, n=len(dd["cpi"]),
                             **{k: statistics.fmean(v) for k, v in dd.items()}))
        print(s, "done", "bad alignments:", bad)
    with open("results/structural.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "method", "ratio", "n", "crr", "cpi", "cpi_strict", "ics"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
