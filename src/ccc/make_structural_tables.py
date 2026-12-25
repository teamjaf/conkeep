"""Write the constraint-level table (CRR / CPI / strict CPI / ICS) and the latency/memory table.

Usage (from the repo root, with PYTHONPATH=src): python -m ccc.make_structural_tables report/tables
Needs results/structural.csv (python -m ccc.structural), results/efficiency_v100*.csv.
"""
import csv
import os
import statistics as st
import sys
from collections import defaultdict

SETS = ["syn_test_id", "syn_test_ood", "squad_test_constraint", "condaqa_test"]
ROWS = [("bm25", "BM25 sentences"), ("bm25_tags", "BM25 + constraint spans"),
        ("llmlingua2", "LLMLingua-2 (public)"), ("llmlingua2_ft_s0", "LLMLingua-2 (retrained)"),
        ("llmlingua2_q", "LLMLingua-2 (retr., +q)"), ("conkeep_base", "ConKeep-base"),
        ("abl_base+span", "\\quad + span decoding"), ("abl_noweight", "ConKeep $-$ weighted loss"),
        ("conkeep_full", "ConKeep")]
METRICS = ["crr", "cpi", "cpi_strict", "ics"]


def cpi_table(out):
    by = defaultdict(dict)
    for r in csv.DictReader(open("results/structural.csv")):
        by[(r["method"], float(r["ratio"]))][r["set"]] = r

    def val(method, ratio, metric):
        seeds = [f"{method}_s{i}" for i in range(3)] if (f"{method}_s0", ratio) in by else [method]
        per_seed = [st.fmean(float(by[(m, ratio)][s][metric]) for s in SETS) for m in seeds if (m, ratio) in by]
        return 100 * st.fmean(per_seed)

    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.6pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{$r{=}0.1$} & \multicolumn{4}{c}{$r{=}0.2$}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Method & CRR & CPI & CPI$_s$ & ICS$\downarrow$ & CRR & CPI & CPI$_s$ & ICS$\downarrow$\\", r"\midrule"]
    for key, label in ROWS:
        cells = [f"{val(key, r, m):.1f}" for r in (0.1, 0.2) for m in METRICS]
        if key == "conkeep_full":
            lines.append(r"\midrule")
        lines.append(label + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Word-level (CRR) vs.\ constraint-level (CPI, strict CPI$_s$) preservation and irrelevant "
              r"constraint survival (ICS, lower is better), in \%, averaged over the four test sets; 3-seed means "
              r"(seed std $\le$0.8 for CPI, $\le$1.7 for ICS).}",
              r"\label{tab:cpi}", r"\end{table}"]
    open(os.path.join(out, "cpi.tex"), "w").write("\n".join(lines) + "\n")


def latency_table(out):
    eff = {}
    for tag, f in (("short", "results/efficiency_v100.csv"), ("long", "results/efficiency_v100_long.csv")):
        for r in csv.DictReader(open(f)):
            eff[(tag, r["method"])] = {k: float(v) for k, v in r.items() if k not in ("method", "sets")}
    rows = [("full", "Full context", None), ("bm25", "BM25 sentences", 0),
            ("llmlingua2_q_s0", "LLMLingua-2 (retr., +q)", 177e6 * 4 / 1e6),
            ("conkeep_full_s0", "ConKeep", 14e6 * 4 / 1e6)]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & Weights & \multicolumn{2}{c}{TTFT (ms)} & \multicolumn{2}{c}{Latency (ms)} & \multicolumn{2}{c}{Peak (GB)}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Method & (MB) & short & long & short & long & short & long\\", r"\midrule"]
    for key, label, w in rows:
        c = []
        for col in ("ttft", "lat", "peak"):
            for tag in ("short", "long"):
                e = eff[(tag, key)]
                comp = e["comp_ms"]
                if col == "ttft":
                    c.append(f"{comp + e['prefill_ms_bs1']:.0f}")
                elif col == "lat":
                    c.append(f"{comp + e['read_ms_bs1']:.0f}")
                else:
                    c.append(f"{e['peak_GB_bs32']:.2f}")
        wcell = "--" if w is None else f"{w:.0f}"
        lines.append(f"{label} & {wcell} & " + " & ".join(c) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Latency and memory per query (V100, $r{=}0.2$, seed 0). Short: setting of "
              r"Table~\ref{tab:efficiency}; long: SQuAD-C-Long (1,186 tokens). Weights: compressor, fp32. TTFT: "
              r"GPU compression plus one reader forward pass; latency: compression plus generation (both batch 1). "
              r"Peak: reader GPU memory at batch 32.}",
              r"\label{tab:latency}", r"\end{table}"]
    open(os.path.join(out, "latency.tex"), "w").write("\n".join(lines) + "\n")
    for tag in ("short", "long"):
        for key in ("full", "llmlingua2_q_s0", "conkeep_full_s0"):
            e = eff[(tag, key)]
            print(tag, key, "cpu TTFT", round(e.get("comp_cpu_ms", 0) + e["prefill_ms_bs1"], 1),
                  "peak bs1", e["peak_GB_bs1"], "peak sorted", e["peak_GB_bs32sorted"])


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "report/tables"
    os.makedirs(out, exist_ok=True)
    cpi_table(out)
    latency_table(out)
