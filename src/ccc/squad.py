"""Real-text data from SQuAD v1.1.

* Silver training labels: content words of the answer-bearing sentence (+ answer
  words) are kept; everything else is dropped.
* SQuAD-Constraint eval subset: dev questions whose gold answer is a quantity or
  date, or whose answer sentence contains a negation/exception cue.
"""
import json
import random
import re

from datasets import load_dataset

from .tagger import EXC, NEG, QTY, TIME, tag_words

STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "as", "is", "was", "were", "are",
    "be", "been", "by", "with", "that", "this", "which", "it", "its", "from", "their", "his", "her",
}
_sent_end = re.compile(r"[.!?]$")


def _words_and_char_starts(text):
    words, starts = [], []
    for m in re.finditer(r"\S+", text):
        words.append(m.group())
        starts.append(m.start())
    return words, starts


def _sentence_ids(words):
    sid, out = 0, []
    for w in words:
        out.append(sid)
        if _sent_end.search(w):
            sid += 1
    return out


def convert(row):
    ctx = row["context"]
    words, starts = _words_and_char_starts(ctx)
    a_text = row["answers"]["text"][0]
    a_start = row["answers"]["answer_start"][0]
    a_end = a_start + len(a_text)
    in_ans = [s < a_end and s + len(w) > a_start for w, s in zip(words, starts)]
    if not any(in_ans):
        return None
    sids = _sentence_ids(words)
    ans_sids = {sids[i] for i, f in enumerate(in_ans) if f}
    labels = []
    for i, w in enumerate(words):
        keep = in_ans[i] or (sids[i] in ans_sids and re.sub(r"\W", "", w.lower()) not in STOP)
        labels.append(int(keep))
    return dict(id=row["id"], question=row["question"], answer=a_text,
                answers=list(dict.fromkeys(row["answers"]["text"])), words=words, labels=labels,
                answer_type="span", domain="squad", kind="squad")


def is_constraint_example(ex):
    tags, _ = tag_words(ex["words"])
    a_tags, _ = tag_words(ex["answer"].split())
    if any(t in (QTY, TIME) for t in a_tags):
        return "qty/time-answer"
    sids = _sentence_ids(ex["words"])
    ans = {sids[i] for i, l in enumerate(ex["labels"]) if l}
    if any(t in (NEG, EXC) for t, s in zip(tags, sids) if s in ans):
        return "neg/exc-evidence"
    return None


def build(out_dir, n_train=6000, n_test=600, seed=13):
    ds = load_dataset("rajpurkar/squad")
    rng = random.Random(seed)
    tr_idx = rng.sample(range(len(ds["train"])), n_train * 2)
    train = []
    for i in tr_idx:
        ex = convert(ds["train"][i])
        if ex and len(ex["words"]) <= 300:
            train.append(ex)
        if len(train) >= n_train:
            break
    test = []
    dev = ds["validation"]
    order = list(range(len(dev)))
    rng.shuffle(order)
    seen_ctx = set()
    for i in order:
        ex = convert(dev[i])
        if not ex or len(ex["words"]) > 300 or dev[i]["context"] in seen_ctx:
            continue
        kind = is_constraint_example(ex)
        if kind:
            ex["kind"] = kind
            seen_ctx.add(dev[i]["context"])
            test.append(ex)
        if len(test) >= n_test:
            break
    for name, rows in (("squad_train", train), ("squad_test_constraint", test)):
        with open(f"{out_dir}/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return len(train), len(test)
