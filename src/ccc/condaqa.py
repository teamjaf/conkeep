"""CondaQA-C: real Wikipedia passages with human-written questions that hinge on a negation cue.

From the CondaQA test set (Ravichander et al., 2022) we keep original (unedited) passages and yes/no
questions, one question per passage. `cue_idx` marks the annotated negation cue in the passage; for this
set CRR is the share of cue words kept (the cue is often affixal, e.g. "unsuccessful", which our tagger
does not tag). `labels` marks the words of the sentence that contains the cue.
"""
import json
import random
import re

from .reader import is_yesno

_strip = re.compile(r"^\W+|\W+$")


def _norm(w):
    return _strip.sub("", w.lower())


def _find(words, sent_words):
    n = len(sent_words)
    target = [_norm(w) for w in sent_words]
    for s in range(len(words) - n + 1):
        if [_norm(w) for w in words[s:s + n]] == target:
            return s
    return -1


def build(out_dir, seed=0):
    from datasets import load_dataset
    rows = [r for r in load_dataset("lasha-nlp/CONDAQA")["test"]
            if r["PassageEditID"] == 0 and r["label"] in ("YES", "NO") and is_yesno(r["sentence2"])]
    rng = random.Random(seed)
    rng.shuffle(rows)
    seen, out, skipped = set(), [], 0
    for r in rows:
        if r["PassageID"] in seen:
            continue
        words = r["original passage"].split()
        sent = r["original sentence"].split()
        s = _find(words, sent)
        cue = [_norm(w) for w in r["original cue"].split()]
        cue_idx = []
        if s >= 0:
            for i in range(s, s + len(sent)):
                w = _norm(words[i])
                if any(c and (w == c or c in w) for c in cue):
                    cue_idx.append(i)
        if not cue_idx:
            skipped += 1
            continue
        seen.add(r["PassageID"])
        labels = [1 if s <= i < s + len(sent) else 0 for i in range(len(words))]
        out.append(dict(id=f"condaqa-{r['SampleID']}", kind="neg", question=r["sentence2"],
                        answer=r["label"].lower(), answer_type="yesno", words=words, labels=labels,
                        cue_idx=cue_idx, cue=r["original cue"]))
    with open(f"{out_dir}/condaqa_test.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return dict(kept=len(out), skipped_no_cue=skipped)


if __name__ == "__main__":
    import sys
    print(build(sys.argv[1] if len(sys.argv) > 1 else "../data"))
