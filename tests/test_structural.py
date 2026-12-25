"""Constraint-level metrics: CPI, strict CPI and ICS, and the mask alignment they are computed from."""
import random

import pytest

from ccc.structural import align, example_metrics, sentence_ids, word_crr

# "Interns may not park here." is the target rule; "Managers cannot smoke." is an irrelevant constraint.
WORDS = "Interns may not park here. Managers cannot smoke.".split()
LABELS = [1, 0, 1, 1, 0, 0, 0, 0]  # gold: Interns, not, park
EX = {"words": WORDS, "labels": LABELS}
# tagger spans: "not park" (needed; scope = Interns) and "cannot smoke." (irrelevant)


def mask(*kept):
    return [1 if w in kept else 0 for w in range(len(WORDS))]


def test_everything_kept():
    assert example_metrics(EX, [1] * len(WORDS)) == (1.0, 1.0, 1.0)


def test_constraint_kept_but_scope_lost():
    # "not park" survives but not "Interns": CRR counts it as preserved, CPI does not
    keep = mask(2, 3)
    assert word_crr(EX, keep) == 1.0
    cpi, strict, ics = example_metrics(EX, keep)
    assert (cpi, strict, ics) == (0.0, 0.0, 0.0)


def test_split_constraint_earns_nothing():
    # "Interns not": the negation cue survives without its head word
    keep = mask(0, 2)
    assert word_crr(EX, keep) == 0.5
    assert example_metrics(EX, keep)[:2] == (0.0, 0.0)


def test_irrelevant_constraint_survival():
    keep = mask(0, 2, 3, 5, 6, 7)
    assert example_metrics(EX, keep) == (1.0, 1.0, 1.0)
    assert example_metrics(EX, mask(0, 2, 3))[2] == 0.0


def test_partial_scope_gives_partial_credit():
    words = "Interns and guests may not park here.".split()
    labels = [1, 0, 1, 0, 1, 1, 0]  # scope of "not park" = Interns, guests
    ex = {"words": words, "labels": labels}
    keep = [1, 0, 0, 0, 1, 1, 0]
    cpi, strict, _ = example_metrics(ex, keep)
    assert cpi == pytest.approx(0.5)
    assert strict == 0.0


def test_condaqa_style_cue_index():
    ex = {"words": "The plan was not approved by the board.".split(), "labels": [0, 1, 0, 1, 1, 0, 0, 0],
          "cue_idx": [3]}
    keep = [0, 1, 0, 1, 1, 0, 0, 0]
    assert word_crr(ex, keep) == 1.0
    assert example_metrics(ex, keep)[0] == 1.0


def test_sentence_ids():
    assert sentence_ids(WORDS) == [0, 0, 0, 0, 0, 1, 1, 1]


def _runs(m):
    return sum(1 for i, v in enumerate(m) if v and (i == 0 or not m[i - 1]))


def test_align_recovers_the_kept_words():
    rng = random.Random(0)
    vocab = ["a", "b", "not", "the", "c"]
    for _ in range(500):
        words = [rng.choice(vocab) for _ in range(rng.randint(1, 25))]
        true = [rng.random() < 0.4 for _ in words]
        ctx = " ".join(w for w, k in zip(words, true) if k)
        m = align(words, ctx)
        assert " ".join(w for w, k in zip(words, m) if k) == ctx
        assert _runs(m) <= _runs(true)  # fewest contiguous runs among valid alignments


def test_align_prefers_contiguous_runs():
    words = "the cat is not the cat".split()
    assert align(words, "not the cat") == [0, 0, 0, 1, 1, 1]
