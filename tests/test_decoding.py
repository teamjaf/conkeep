"""Span-protected decoding (Algorithm 1) and its approximation bound (Proposition 1)."""
import itertools
import random

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("rank_bm25")
from ccc.compressors import budget, span_protected_mask, topk_mask  # noqa: E402


def units_of(n, spans):
    covered = {i for a, b, _ in spans for i in range(a, b)}
    return [list(range(a, b)) for a, b, _ in spans] + [[i] for i in range(n) if i not in covered]


def random_instance(rng, n, max_len):
    spans, i = [], 0
    while i < n:
        if rng.random() < 0.35:
            length = rng.randint(2, max_len)
            if i + length <= n:
                spans.append((i, i + length, 1))
                i += length
                continue
        i += 1
    scores = [rng.random() for _ in range(n)]
    return scores, spans


def test_budget():
    assert budget(137, 0.2) == 27
    assert budget(3, 0.1) == 1  # never empty


def test_never_splits_a_span_and_respects_budget():
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randint(1, 40)
        scores, spans = random_instance(rng, n, 5)
        k = rng.randint(1, n)
        keep = span_protected_mask(scores, spans, k)
        assert sum(keep) <= k
        for a, b, _ in spans:
            assert len({keep[i] for i in range(a, b)}) == 1, "span was split"


def test_without_spans_equals_top_k():
    rng = random.Random(1)
    for _ in range(200):
        n = rng.randint(1, 30)
        scores = [rng.random() for _ in range(n)]
        k = rng.randint(1, n)
        assert span_protected_mask(scores, [], k) == topk_mask(scores, k)


def test_confident_cue_brings_its_span():
    # "not allowed": the encoder is sure about "not" but not about "allowed"
    words = ["you", "are", "not", "allowed", "here"]
    scores = [0.1, 0.1, 0.95, 0.2, 0.3]
    keep = span_protected_mask(scores, [(2, 4, 1)], 2)
    assert [w for w, k in zip(words, keep) if k] == ["not", "allowed"]


def test_paper_example_max_ranking():
    # Method section, k = 3: span (0.99, 0.10, 0.10) is preferred to three single words at 0.85
    scores = [0.99, 0.10, 0.10, 0.85, 0.85, 0.85]
    keep = span_protected_mask(scores, [(0, 3, 1)], 3)
    assert keep == [True, True, True, False, False, False]


def _optimum(scores, units, k):
    best = 0.0
    for r in range(len(units) + 1):
        for combo in itertools.combinations(units, r):
            if sum(len(u) for u in combo) <= k:
                best = max(best, sum(scores[i] for u in combo for i in u))
    return best


def test_proposition_1_bound_holds():
    """Greedy value >= (1 - L/k) / (L + 1) * OPT whenever k > L, checked against brute force."""
    rng = random.Random(2)
    checked = 0
    for _ in range(1500):
        n = rng.randint(2, 11)
        scores, spans = random_instance(rng, n, 5)
        units = units_of(n, spans)
        L = max(len(u) for u in units)
        for k in range(L + 1, n + 1):
            keep = span_protected_mask(scores, spans, k)
            value = sum(s for s, kept in zip(scores, keep) if kept)
            opt = _optimum(scores, units, k)
            assert value >= (1 - L / k) / (L + 1) * opt - 1e-9
            checked += 1
    assert checked > 1000
