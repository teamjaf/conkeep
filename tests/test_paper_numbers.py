"""Headline numbers of the paper, recomputed from the result files in results/."""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import pytest

RES = Path(__file__).resolve().parents[1] / "results"
SETS = ["syn_test_id", "syn_test_ood", "squad_test_constraint", "condaqa_test"]


def mean_over_sets(path, family, ratio, metric):
    """Average over the four test sets of the per-set mean over seeds (as in the paper's tables)."""
    if not path.exists():
        pytest.skip(f"{path} not present")
    per_set = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            m = r["method"]
            if float(r["ratio"]) != ratio:
                continue
            if m == family or (m.rsplit("_s", 1)[0] == family and m.rsplit("_s", 1)[-1].isdigit()):
                per_set[r["set"]].append(float(r[metric]))
    assert set(per_set) == set(SETS)
    return 100 * statistics.fmean(statistics.fmean(v) for v in per_set.values())


@pytest.mark.parametrize("family, ratio, expected", [
    ("conkeep_full", 0.2, 70.5),   # abstract: 70.5% with 20% of the words
    ("full", 1.0, 70.8),           # ... against 70.8% with the full context
    ("conkeep_full", 0.1, 65.0),
    ("conkeep_base", 0.2, 70.0),
    ("llmlingua2_q", 0.2, 70.9),
    ("llmlingua2", 0.2, 42.4),     # public LLMLingua-2
])
def test_accuracy(family, ratio, expected):
    assert round(mean_over_sets(RES / "summary.csv", family, ratio, "acc"), 1) == expected


@pytest.mark.parametrize("family, ratio, metric, expected", [
    ("conkeep_full", 0.1, "cpi", 62.7),
    ("conkeep_base", 0.1, "cpi", 54.6),
    ("llmlingua2_q", 0.1, "cpi", 55.4),
    ("conkeep_full", 0.2, "cpi", 80.0),
    ("conkeep_full", 0.1, "cpi_strict", 43.8),
    ("bm25_tags", 0.2, "cpi", 42.4),
    ("bm25_tags", 0.2, "cpi_strict", 13.8),
    ("conkeep_full", 0.2, "ics", 17.2),
])
def test_constraint_preservation(family, ratio, metric, expected):
    assert round(mean_over_sets(RES / "structural.csv", family, ratio, metric), 1) == expected


def test_cpi_gain_from_constraint_awareness():
    gain = (mean_over_sets(RES / "structural.csv", "conkeep_full", 0.1, "cpi")
            - mean_over_sets(RES / "structural.csv", "conkeep_base", 0.1, "cpi"))
    assert round(gain) == 8  # abstract: "raises CPI by 8 points at the tightest budget"


def _eff(name):
    path = RES / name
    if not path.exists():
        pytest.skip(f"{path} not present")
    with open(path) as f:
        return {r["method"]: {k: float(v) for k, v in r.items() if k not in ("method", "sets")} for r in csv.DictReader(f)}


def test_long_context_costs():
    e = _eff("efficiency_v100_long.csv")
    full, ck, ll2q = e["full"], e["conkeep_full_s0"], e["llmlingua2_q_s0"]
    assert round(full["prefill_ms_bs1"]) == 133                       # TTFT 133 ms ...
    assert round(ck["comp_ms"] + ck["prefill_ms_bs1"]) == 52           # ... to 52 ms
    assert round(full["peak_GB_bs32"], 1) == 8.1                      # peak memory 8.1 ...
    assert round(ck["peak_GB_bs32"], 1) == 4.5                        # ... to 4.5 GB
    saving = 1 - (ck["comp_J"] + ck["read_J_bs32sorted"]) / full["read_J_bs32sorted"]
    assert round(100 * saving) == 61                                  # up to 61% less energy
    assert round(ll2q["comp_cpu_ms"] / ck["comp_cpu_ms"]) == 6        # 4-6x faster on a CPU (long)


def test_short_context_cpu_speedup():
    e = _eff("efficiency_v100.csv")
    assert round(e["llmlingua2_q_s0"]["comp_cpu_ms"] / e["conkeep_full_s0"]["comp_cpu_ms"]) == 4
