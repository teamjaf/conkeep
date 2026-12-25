"""Rule-based constraint tagger: the spans quoted in the paper, and the properties decoding relies on."""
import json
from pathlib import Path

import pytest

from ccc.tagger import EXC, NEG, NONE, QTY, TIME, tag_words

DATA = Path(__file__).resolve().parents[1] / "data"
TEST_SETS = ["syn_test_id", "syn_test_ood", "squad_test_constraint", "condaqa_test"]


def spans_of(sentence):
    words = sentence.split()
    _, spans = tag_words(words)
    return [(" ".join(words[a:b]), t) for a, b, t in spans]


def test_intro_example():
    assert spans_of("Refunds are not available after 30 days unless the item is faulty.") == [
        ("not available", NEG), ("after 30 days", TIME), ("unless the item", EXC)]


def test_overlapping_cues_earlier_cue_wins():
    # Method section: "no more than 12 credits" -> NEG "no more" + QTY "than 12 credits"
    assert spans_of("Students may take no more than 12 credits per term.") == [
        ("no more", NEG), ("than 12 credits", QTY)]


@pytest.mark.parametrize("sentence, expected", [
    ("Interns may not park here.", [("not park", NEG)]),
    ("The report is due by March 15.", [("by March 15.", TIME)]),
    ("You may borrow at most 5 books.", [("at most 5 books.", QTY)]),
])
def test_basic_types(sentence, expected):
    assert spans_of(sentence) == expected


def test_modal_may_is_not_a_month():
    assert spans_of("Staff may park here.") == []


@pytest.mark.parametrize("sentence, expected", [
    # "Where lexical spans fall short": the fixed windows the paper reports
    ("Employees are not, under any circumstances, permitted to disclose confidential information.",
     [("not, under", NEG)]),
    ("Students may submit assignments after the deadline unless they have previously received an extension.",
     [("after", TIME), ("deadline", TIME), ("unless they have", EXC)]),
    ("Staff may access the laboratory after 6 pm if they have security clearance, except contractors, "
     "who require approval from the laboratory manager.",
     [("after 6", TIME), ("except contractors, who", EXC)]),
])
def test_paper_failure_cases(sentence, expected):
    assert spans_of(sentence) == expected


def test_tags_match_spans():
    words = "Refunds are not available after 30 days unless the item is faulty.".split()
    tags, spans = tag_words(words)
    expect = [NONE] * len(words)
    for a, b, t in spans:
        expect[a:b] = [t] * (b - a)
    assert tags == expect


def _load(name):
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        pytest.skip(f"{path} not present")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("name", TEST_SETS)
def test_spans_disjoint_and_at_most_five_words(name):
    """Spans never overlap, and the longest span is L = 5 on every test set (Proposition 1)."""
    longest = 0
    for ex in _load(name):
        words = ex["words"]
        _, spans = tag_words(words)
        last = 0
        for a, b, _ in spans:
            assert 0 <= a < b <= len(words)
            assert a >= last, "spans overlap"
            last = b
            longest = max(longest, b - a)
    assert longest <= 5
