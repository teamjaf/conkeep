"""SQuAD-C-Long: the SQuAD-C questions with longer, retrieval-like contexts.

Each question's gold paragraph is placed at a random position among paragraphs from *other* SQuAD dev
articles until the context has at least `target_words` words. Gold keep-labels are those of the gold
paragraph; every distractor word is labelled 0. Question ids, answers and kinds are unchanged.

python -m ccc.squad_long ../data            -> ../data/squad_long.jsonl
"""
import json
import os
import random
import sys

from datasets import load_dataset


def build(data_dir, target_words=750, seed=7):
    dev = load_dataset("rajpurkar/squad")["validation"]
    title_of, paras = {}, {}
    for row in dev:
        title_of[row["id"]] = row["title"]
        paras.setdefault(row["context"], row["title"])
    pool = [(c.split(), t) for c, t in paras.items()]
    rng = random.Random(seed)
    out = []
    with open(os.path.join(data_dir, "squad_test_constraint.jsonl"), encoding="utf-8") as f:
        test = [json.loads(l) for l in f]
    for ex in test:
        title = title_of[ex["id"]]
        blocks, n = [(ex["words"], ex["labels"])], len(ex["words"])
        while n < target_words:
            w, t = pool[rng.randrange(len(pool))]
            if t == title:
                continue
            blocks.append((w, [0] * len(w)))
            n += len(w)
        gold = blocks.pop(0)
        blocks.insert(rng.randrange(len(blocks) + 1), gold)
        words = [w for b in blocks for w in b[0]]
        labels = [l for b in blocks for l in b[1]]
        out.append(dict(ex, words=words, labels=labels, domain="squad_long"))
    with open(os.path.join(data_dir, "squad_long.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return len(out), sum(len(r["words"]) for r in out) / len(out)


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "../data"))
