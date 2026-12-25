"""Turn results/summary.csv into LaTeX tables and PDF figures for the paper.

Usage: python -m ccc.make_report ../results ../report
"""
import json
import os
import re
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
# AAAI rejects PDFs with Type 3 fonts: embed TrueType (Type 42) instead
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

SETS = [("syn_test_id", "Syn-ID"), ("syn_test_ood", "Syn-OOD"), ("squad_test_constraint", "SQuAD-C"),
        ("condaqa_test", "CondaQA")]
SYN = ["syn_test_id", "syn_test_ood"]
MAIN = [("truncate", "Truncation"), ("random", "Random drop"), ("bm25", "BM25 sentences"),
        ("bm25_tags", "BM25 + constraint spans"),
        ("selective_context", "Selective Context"), ("llmlingua2", "LLMLingua-2 (public)"),
        ("longllmlingua", "LongLLMLingua (0.5B LM)"),
        ("llmlingua2_ft", "LLMLingua-2 (retrained)"), ("llmlingua2_q", "LLMLingua-2 (retrained, + question)"),
        ("conkeep_base", "ConKeep-base (14M)"), ("conkeep_full", "ConKeep (14M, ours)")]
# CVD-validated categorical palette (8 slots); markers give a second encoding
COLORS = {"conkeep_full": "#2a78d6", "conkeep_base": "#eb6834", "llmlingua2": "#1baf7a", "llmlingua2_ft": "#e34948",
          "selective_context": "#eda100", "bm25": "#e87ba4", "truncate": "#008300", "random": "#6250d6",
          # variants share their family's colour and are told apart by a dashed line and their own marker
          "llmlingua2_q": "#e34948", "longllmlingua": "#1baf7a", "bm25_tags": "#e87ba4"}
DASHED = {"llmlingua2_q", "longllmlingua", "bm25_tags"}
MARKERS = {"conkeep_full": "o", "conkeep_base": "s", "llmlingua2": "^", "llmlingua2_ft": "P", "selective_context": "v",
           "bm25": "D", "truncate": "<", "random": "x", "llmlingua2_q": "X", "longllmlingua": ">", "bm25_tags": "d"}
SET_COLORS = {"syn_test_id": "#008300", "syn_test_ood": "#6250d6", "squad_test_constraint": "#e34948",
              "condaqa_test": "#eda100"}
READERS = [("", "Qwen2.5-1.5B"), ("reader_qwen3b", "Qwen2.5-3B (4-bit)"), ("reader_qwen7b", "Qwen2.5-7B (4-bit)"),
           ("reader_phi35", "Phi-3.5-mini (3.8B)")]


def load(res):
    df = pd.read_csv(os.path.join(res, "summary.csv"))
    df["family"] = df["method"].str.replace(r"_s\d+$", "", regex=True)
    df["seed"] = df["method"].str.extract(r"_s(\d+)$")[0]
    return df


def load_raw(res, sub=""):
    """Per-example records of all test sets for one reader (sub = '' for the main 1.5B reader)."""
    rows = []
    for s, _ in SETS:
        p = os.path.join(res, sub, f"raw_{s}.jsonl")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                rows += [{k: v for k, v in json.loads(l).items() if k != "ctx"} for l in f]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["family"] = df["method"].str.replace(r"_s\d+$", "", regex=True)
    df["seed"] = df["method"].str.extract(r"_s(\d+)$")[0].fillna("-")
    return df


def pair_acc(raw):
    """Minimal-pair accuracy on the synthetic sets: both members of a pair answered correctly."""
    d = raw[raw["set"].isin(SYN)].copy()
    d["pair"] = d["id"].str.replace(r"-t$", "", regex=True)
    g = d.groupby(["set", "method", "family", "seed", "ratio", "pair"])["acc"].min().reset_index()
    return g


def paired_bootstrap(raw, a, b, metric, ratio, sets, n_boot=2000, seed=0):
    """Mean difference (a - b) over matched (set, seed, example) pairs, with a 95% CI from a cluster bootstrap
    that resamples questions (all seeds of a question move together, since they share the same text)."""
    d = raw[(raw["ratio"] == ratio) & raw["set"].isin(sets)]
    x = d[d["family"] == a].set_index(["set", "seed", "id"])[metric]
    y = d[d["family"] == b].set_index(["set", "seed", "id"])[metric]
    j = pd.concat([x, y], axis=1, join="inner").dropna()
    if j.empty:
        return None
    diff = (j.iloc[:, 0] - j.iloc[:, 1]).rename("d").reset_index()
    cl = diff.groupby(["set", "id"])["d"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), (n_boot, len(cl)))
    bs = cl[idx, 0].sum(1) / cl[idx, 1].sum(1)
    return dict(diff=diff["d"].mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=len(diff),
                clusters=len(cl))


def significance(res):
    """ConKeep vs ConKeep-base (and vs retrained LLMLingua-2) for every reader -> results/significance.csv."""
    out = []
    for sub, rname in READERS:
        raw = load_raw(res, sub)
        if raw.empty:
            continue
        pa = pair_acc(raw).rename(columns={"pair": "id"})
        for b in ("conkeep_base", "llmlingua2_ft", "llmlingua2_q", "longllmlingua", "bm25_tags"):
            for r in (0.1, 0.2):
                for scope, sets in [("all", [s for s, _ in SETS])] + [(s, [s]) for s, _ in SETS]:
                    for metric, src in (("acc", raw), ("crr", raw)):
                        if metric == "crr" and sub:
                            continue
                        st = paired_bootstrap(src, "conkeep_full", b, metric, r, sets)
                        if st:
                            out.append(dict(reader=rname, vs=b, ratio=r, sets=scope, metric=metric, **st))
                st = paired_bootstrap(pa, "conkeep_full", b, "acc", r, SYN)
                if st:
                    out.append(dict(reader=rname, vs=b, ratio=r, sets="syn", metric="pair_acc", **st))
    sig = pd.DataFrame(out)
    sig.to_csv(os.path.join(res, "significance.csv"), index=False)
    return sig


def agg(df, metric):
    """mean and std over seeds per (set, family, ratio)."""
    g = df.groupby(["set", "family", "ratio"])[metric]
    return g.mean(), g.std().fillna(0), g.count()


def fmt(m, s, n, pct=True, bold=False):
    k = 100 if pct else 1
    txt = f"{m*k:.1f}" + (f"$_{{\\pm{s*k:.1f}}}$" if n > 1 else "")
    return f"\\textbf{{{txt}}}" if bold else txt


def main_table(df, ratios=(0.1, 0.2, 0.33)):
    am, asd, an = agg(df, "acc")
    cm, csd, cn = agg(df, "crr")
    cols = len(SETS) * len(ratios)
    lines = [r"\begin{table*}[t]", r"\centering", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l" + "c" * cols + "c}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{{len(ratios)}}}{{c}}{{{lab} accuracy (\\%)}}" for _, lab in SETS)
             + r" & CRR (\%) \\",
             "".join(f"\\cmidrule(lr){{{2+i*len(ratios)}-{1+(i+1)*len(ratios)}}}" for i in range(len(SETS))),
             "Keep ratio $r$ & " + " & ".join(f"{r:g}" for _ in SETS for r in ratios) + r" & avg@0.2 \\", r"\midrule"]
    full = [am.get((s, "full", 1.0), float("nan")) for s, _ in SETS]
    lines.append("Full context ($r{=}1$) & " + " & ".join(
        f"\\multicolumn{{{len(ratios)}}}{{c}}{{{f*100:.1f}}}" for f in full) + r" & 100.0 \\")
    lines.append(r"\midrule")
    best = {}
    for s, _ in SETS:
        for r in ratios:
            best[(s, r)] = max(am.get((s, f, r), -1) for f, _ in MAIN)
    for fam, lab in MAIN:
        cells = []
        for s, _ in SETS:
            for r in ratios:
                k = (s, fam, r)
                if k in am:
                    cells.append(fmt(am[k], asd[k], an[k], bold=abs(am[k] - best[(s, r)]) < 1e-9))
                else:
                    cells.append("--")
        crr = [cm[(s, fam, 0.2)] for s, _ in SETS if (s, fam, 0.2) in cm]
        cells.append(f"{100*sum(crr)/len(crr):.1f}" if crr else "--")
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Downstream accuracy of a Qwen2.5-1.5B-Instruct reader on compressed contexts at different "
              r"keep ratios $r$ (fraction of context words kept). Rows with $\pm$: mean$\pm$std over 3 training seeds (LLMLingua-2 retrained without the question: seed 0). "
              r"CRR: constraint retention rate (share of answer-relevant constraint words kept; for CondaQA, share of "
              r"annotated negation cues kept), averaged over the four test sets at $r{=}0.2$. Best compressed result "
              r"per column in bold.}",
              r"\label{tab:main}", r"\end{table*}"]
    return "\n".join(lines)


def ablation_table(df, ratios=(0.1, 0.2)):
    rows = [("conkeep_full", "ConKeep (full)"), ("abl_full-span", "\\quad $-$ span-protected decoding"),
            ("abl_noemb", "\\quad $-$ constraint-type embeddings"), ("abl_noweight", "\\quad $-$ constraint-weighted loss"),
            ("conkeep_base", "ConKeep-base (none of the three)"), ("abl_base+span", "ConKeep-base $+$ span decoding")]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "cc" * len(ratios) + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$r{{=}}{r:g}$}}" for r in ratios) + r" \\",
             " & " + " & ".join("Acc & CRR" for _ in ratios) + r" \\", r"\midrule"]
    for fam, lab in rows:
        cells = []
        for r in ratios:
            sub = df[(df["family"] == fam) & (df["ratio"] == r)]
            per_seed = sub.groupby("seed")[["acc", "crr"]].mean()[sub.groupby("seed").size() == len(SETS)]
            if len(per_seed):
                cells += [fmt(per_seed["acc"].mean(), per_seed["acc"].std(), len(per_seed)),
                          fmt(per_seed["crr"].mean(), per_seed["crr"].std(), len(per_seed))]
            else:
                cells += ["--", "--"]
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Ablations: accuracy and CRR (\%) averaged over the four test sets, mean$\pm$std over "
              r"3 training seeds.}",
              r"\label{tab:ablation}", r"\end{table}"]
    return "\n".join(lines)


PARAMS = {"truncate": "0", "random": "0", "bm25": "0", "bm25_tags": "0", "selective_context": "124M",
          "llmlingua2": "177M", "longllmlingua": "494M", "llmlingua2_ft": "177M", "llmlingua2_q": "177M",
          "conkeep_base": "14M", "conkeep_full": "14M"}


def _fam(m):
    return re.sub(r"_s\d+$", "", m)


def efficiency_v100_table(res, df, r=0.2):
    """Energy study on the V100 over the four test sets (same population as the accuracy numbers)."""
    c = pd.read_csv(os.path.join(res, "efficiency_v100.csv"))
    c["family"] = c["method"].map(_fam)
    acc = df[df["ratio"].isin([r, 1.0])].groupby("family")["acc"].mean()
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Compressor (ms/q)} & \multicolumn{4}{c}{GPU energy per query (J): compression + reading} & \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
             r"Method & Params & Tok. & GPU & CPU & batch 32 & sorted 32 & batch 1 & batch 1, above idle & Acc. (\%) \\",
             r"\midrule"]
    names = dict(MAIN, full="Full context")
    for _, row in c.iterrows():
        f = row["family"]
        e = {m: row["comp_J"] + row[f"read_J_{m}"] for m in ("bs32", "bs32sorted", "bs1")}
        edyn = row["comp_Jdyn"] + row["read_Jdyn_bs1"]
        cpu = "--" if not np.isfinite(row["comp_cpu_ms"]) or row["comp_cpu_ms"] == 0 else f"{row['comp_cpu_ms']:.0f}"
        gpu = "--" if row["comp_ms"] == 0 else f"{row['comp_ms']:.1f}"
        lines.append(f"{names.get(f, f)} & {PARAMS.get(f, '--')} & {row['prompt_tokens']:.0f} & {gpu} & {cpu} & "
                     f"{e['bs32']:.2f} & {e['bs32sorted']:.2f} & {e['bs1']:.2f} & {edyn:.2f} & "
                     f"{100 * acc.get(f, float('nan')):.1f} \\\\")
    idle = c["idle_W"].iloc[0]
    lines += [r"\bottomrule", r"\end{tabular}}",
              rf"\caption{{Cost per query at $r{{=}}{r:g}$ on one NVIDIA V100 (16\,GB), 600 questions (150 from each "
              r"test set), Qwen2.5-1.5B reader in half precision, up to 16 new tokens. Tok.: reader prompt tokens. "
              r"Compressor latency is per query (one query at a time) on the GPU and on 8 CPU cores. Energy is GPU "
              r"board energy from NVML for compression plus reading, with the queries in data order (batch 32), "
              rf"sorted by prompt length (sorted 32) or one at a time (batch 1); the last energy column subtracts the "
              rf"idle power of the GPU ({idle:.0f}\,W). Acc.: mean accuracy over the four test sets (as in Table~\ref{{tab:main}}); "
              r"the cost runs use seed-0 models.}",
              r"\label{tab:efficiency}", r"\end{table*}"]
    return "\n".join(lines)


def long_table(res_long, r_list=(0.1, 0.2)):
    """Long-context SQuAD-C: accuracy, CRR and batch-1 energy (seed-0 models)."""
    s = pd.read_csv(os.path.join(res_long, "summary.csv"))
    s["family"] = s["method"].map(_fam)
    s = s[s["method"].isin([m for m in s["method"] if not m.startswith("abl_")])]
    acc = s.groupby(["family", "ratio"])["acc"].mean()
    crr_ = s.groupby(["family", "ratio"])["crr"].mean()
    ep = os.path.join(res_long, "..", "results", "efficiency_v100_long.csv")
    en = {}
    if os.path.exists(ep):
        c = pd.read_csv(ep)
        en = {_fam(m): (cj + rj, cj + rs) for m, cj, rj, rs in zip(c["method"], c["comp_J"], c["read_J_bs1"],
                                                                 c["read_J_bs32sorted"])}
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Acc. (\%)} & CRR (\%) & \multicolumn{2}{c}{Energy (J/q)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
             r"Method & $r{=}0.1$ & $r{=}0.2$ & $r{=}0.2$ & batch 1 & sorted 32 \\", r"\midrule"]
    def e(f, i):
        return f"{en[f][i]:.2f}" if f in en else "--"
    lines.append(f"Full context & \\multicolumn{{2}}{{c}}{{{100*acc.get(('full', 1.0), float('nan')):.1f}}} & 100.0 & "
                 f"{e('full', 0)} & {e('full', 1)} \\\\")
    for f, lab in MAIN:
        if f in ("random", "truncate") or (f, 0.2) not in acc:
            continue
        cells = [f"{100*acc.get((f, rr), float('nan')):.1f}" for rr in r_list]
        lines.append(f"{lab} & " + " & ".join(cells) + f" & {100*crr_.get((f, 0.2), float('nan')):.1f} & "
                     f"{e(f, 0)} & {e(f, 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{SQuAD-C-Long: the 600 SQuAD-C questions with the gold paragraph placed among paragraphs "
              r"from other articles (823 words on average). Qwen2.5-1.5B reader, seed-0 compressors, energy on the "
              r"V100 at $r{=}0.2$ (300 questions).}",
              r"\label{tab:long}", r"\end{table}"]
    return "\n".join(lines)


def load_cost(res, df):
    """Clean per-query cost measurements (fast_eval --phase eff) if present, else the main summary."""
    p = os.path.join(res, "efficiency.csv")
    if not os.path.exists(p):
        return df
    c = pd.read_csv(p)
    c["family"] = c["method"].str.replace(r"_s\d+$", "", regex=True)
    c["seed"] = c["method"].str.extract(r"_s(\d+)$")[0]
    return c


def efficiency_table(df, r=0.2):
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Method & Params & Tok. & Comp. & Read & Energy \\",
             r" & & & (ms/q) & (ms/q) & (J/q) \\", r"\midrule"]
    d = df[df["seed"].isna() | (df["seed"] == "0")]

    def row(fam, ratio, lab):
        sub = d[(d["family"] == fam) & (d["ratio"] == ratio)]
        if sub.empty:
            return None
        e = (sub["comp_J"] + sub["read_J"]).mean()
        return (f"{lab} & {PARAMS.get(fam, '--')} & {sub['prompt_tokens'].mean():.0f} & {sub['comp_ms'].mean():.1f} & "
                f"{sub['read_ms'].mean():.0f} & {e:.2f} \\\\")

    out = [row("full", 1.0, "Full context")]
    out += [row(f, r, lab) for f, lab in MAIN]
    lines += [x for x in out if x]
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{Cost per query at $r{{=}}{r:g}$ on SQuAD-C (300 questions; RTX~4050 Laptop GPU, "
              r"6\,GB; seed 0). Tok.: reader prompt tokens; Comp.: compressor time per query (unbatched); Read: "
              r"reader time per query (batch 32, up to 16 new tokens); Energy: GPU energy for compression + reading.}",
              r"\label{tab:efficiency}", r"\end{table}"]
    return "\n".join(lines)


def ratio_figure(df, path):
    am, asd, _ = agg(df, "acc")
    fig, axes = plt.subplots(1, len(SETS), figsize=(7.0, 2.0), sharey=False)
    for ax, (s, lab) in zip(axes, SETS):
        for fam, name in MAIN:
            rs = sorted(r for (ss, f, r) in am.index if ss == s and f == fam)
            if not rs:
                continue
            ys = [am[(s, fam, r)] * 100 for r in rs]
            ax.plot(rs, ys, marker=MARKERS[fam], ms=3.5, lw=1.8 if fam == "conkeep_full" else 1.0,
                    ls="--" if fam in DASHED else "-", color=COLORS[fam], label=name,
                    zorder=3 if fam == "conkeep_full" else 2)
        if (s, "full", 1.0) in am:
            ax.axhline(am[(s, "full", 1.0)] * 100, ls="--", lw=0.8, color="black", label="Full context")
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("keep ratio $r$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("accuracy (%)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def kind_figure(df, path, r=0.2, tset="syn_test_ood"):
    kinds = [("acc_neg", "negation"), ("acc_exc", "exception"), ("acc_unless", "unless"), ("acc_qty", "quantity"),
             ("acc_time", "deadline")]
    fams = [("selective_context", "Sel. Context"), ("llmlingua2", "LLMLingua-2"), ("conkeep_base", "ConKeep-base"),
            ("conkeep_full", "ConKeep")]
    d = df[(df["set"] == tset) & (df["ratio"] == r)]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    w = 0.8 / len(fams)
    for j, (fam, lab) in enumerate(fams):
        sub = d[d["family"] == fam]
        if sub.empty:
            continue
        ys = [sub[k].mean() * 100 for k, _ in kinds]
        ax.bar([i + (j - len(fams) / 2 + 0.5) * w for i in range(len(kinds))], ys, w * 0.9, color=COLORS[fam],
               label=lab)
    if (tset, "full", 1.0) in set(zip(df["set"], df["family"], df["ratio"])):
        full = df[(df["set"] == tset) & (df["family"] == "full")]
        ax.scatter(range(len(kinds)), [full[k].mean() * 100 for k, _ in kinds], marker="_", s=120, color="black",
                   zorder=4, label="Full context")
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([k for _, k in kinds], fontsize=7)
    ax.set_ylabel("accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def crr_lam_figure(df, res, path, tset="squad_test_constraint"):
    """(a) CRR vs keep ratio on real text; (b) CRR@r=0.1 vs constraint-loss weight lambda (seed 0)."""
    cm, _, _ = agg(df, "crr")
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.1))
    show = {"bm25", "bm25_tags", "llmlingua2", "longllmlingua", "llmlingua2_ft", "llmlingua2_q", "conkeep_base",
            "conkeep_full"}
    for fam, name in MAIN:
        if fam not in show:
            continue
        rs = sorted(r for (ss, f, r) in cm.index if ss == tset and f == fam)
        if not rs:
            continue
        a.plot(rs, [cm[(tset, fam, r)] * 100 for r in rs], marker=MARKERS[fam], ms=3, color=COLORS[fam],
               ls="--" if fam in DASHED else "-", lw=1.6 if fam == "conkeep_full" else 0.9, label=name)
    a.set_title("(a) CRR on SQuAD-C", fontsize=7)
    a.set_xlabel("keep ratio $r$", fontsize=7)
    a.set_ylabel("CRR (%)", fontsize=7)
    lam = pd.read_csv(os.path.join(res, "lam_sweep.csv"))
    lam = lam[lam["ratio"] == 0.1]
    lam["span"] = lam["method"].str.endswith("+span")
    lam["lam"] = lam["method"].str.extract(r"lam(\d+)")[0].astype(float).fillna(3.0)
    for s, lab in SETS:
        for span, ls in ((True, "-"), (False, ":")):
            sub = lam[(lam["set"] == s) & (lam["span"] == span)].sort_values("lam")
            if sub.empty:
                continue
            b.plot(sub["lam"], sub["crr"] * 100, ls=ls, marker="o", ms=2.5, color=SET_COLORS[s], lw=1.0,
                   label=f"{lab}" if span else None)
    b.set_xscale("log")
    b.set_xticks([1, 2, 3, 5, 10])
    b.set_xticklabels(["1", "2", "3", "5", "10"])
    b.set_title("(b) CRR at $r{=}0.1$ vs. $\\lambda$", fontsize=7)
    b.set_xlabel("loss weight $\\lambda$", fontsize=7)
    for ax in (a, b):
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.3, lw=0.5)
    # label the line groups directly (a legend box would cover the lines); key only the line style
    b.set_ylim(12, 104)
    present = set(lam["set"])
    for s, lab, x, y in (("syn_test_id", "Syn-ID", 1.0, 82), ("syn_test_ood", "Syn-OOD", 2.3, 82),
                         ("squad_test_constraint", "SQuAD-C", 1.0, 70), ("condaqa_test", "CondaQA", 1.0, 24)):
        if s in present:
            b.text(x, y, lab, color=SET_COLORS[s], fontsize=5.5)
    from matplotlib.lines import Line2D
    b.legend([Line2D([], [], color="black", lw=1.0), Line2D([], [], color="black", lw=1.0, ls=":")],
             ["span dec.", "no span dec."], fontsize=5, frameon=False, loc="lower right", handlelength=1.8,
             labelspacing=0.2, borderaxespad=0.2)
    h, l = a.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.25, 1, 1))
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=5.5, frameon=False, bbox_to_anchor=(0.5, 0.25),
               handlelength=1.8, labelspacing=0.25, columnspacing=1.0)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def energy_figure_v100(df, res, path, r=0.2, mode="bs1"):
    """Mean accuracy over the four test sets vs. V100 energy per query (compression + reading, same 4-set mix)."""
    am = df.groupby(["family", "ratio"])["acc"].mean()
    c = pd.read_csv(os.path.join(res, "efficiency_v100.csv"))
    c["family"] = c["method"].map(_fam)
    en = {f: cj + rj for f, cj, rj in zip(c["family"], c["comp_J"], c[f"read_J_{mode}"])}
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    for fam, name in MAIN:
        if fam in en and (fam, r) in am:
            ax.scatter(en[fam], am[(fam, r)] * 100, marker=MARKERS[fam], s=28, color=COLORS[fam], zorder=3,
                       edgecolors="white", linewidths=0.6, label=name)
    ax.scatter(en["full"], am[("full", 1.0)] * 100, marker="*", s=60, color="black", zorder=3, label="Full context")
    ax.set_xscale("log")
    ax.set_xlabel("V100 energy per query, batch 1 (J, log scale)", fontsize=7)
    ax.set_ylabel("mean accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.28, 1, 1))
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=5, frameon=False, bbox_to_anchor=(0.5, 0.28))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def energy_figure(df, path, r=0.2, cost=None):
    """Mean accuracy over the test sets vs. GPU energy per query (compression + reading)."""
    am = df.groupby(["family", "ratio"])["acc"].mean()
    d = df if cost is None else cost
    d = d[d["seed"].isna() | (d["seed"] == "0")]
    en = (d["comp_J"] + d["read_J"]).groupby([d["family"], d["ratio"]]).mean()
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    for fam, name in MAIN:
        ax.scatter(en[(fam, r)], am[(fam, r)] * 100, marker=MARKERS[fam], s=28, color=COLORS[fam], zorder=3,
                   edgecolors="white", linewidths=0.6, label=name)
    ax.scatter(en[("full", 1.0)], am[("full", 1.0)] * 100, marker="*", s=60, color="black", zorder=3,
               label="Full context")
    ax.set_xlabel("GPU energy per query (J)", fontsize=8)
    ax.set_ylabel("mean accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=5.5, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def pair_table(raw, ratios=(0.1, 0.2)):
    """Minimal-pair accuracy (both twins correct) on Syn-ID / Syn-OOD."""
    pa = pair_acc(raw)
    per = pa.groupby(["set", "family", "seed", "ratio"])["acc"].mean()
    m, sd, n = per.groupby(level=[0, 1, 3]).mean(), per.groupby(level=[0, 1, 3]).std().fillna(0), \
        per.groupby(level=[0, 1, 3]).count()
    syn = [(s, lab) for s, lab in SETS if s in SYN]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{l" + "c" * (len(syn) * len(ratios)) + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{{len(ratios)}}}{{c}}{{{lab}}}" for _, lab in syn) + r" \\",
             "".join(f"\\cmidrule(lr){{{2+i*len(ratios)}-{1+(i+1)*len(ratios)}}}" for i in range(len(syn))),
             "$r$ & " + " & ".join(f"{r:g}" for _ in syn for r in ratios) + r" \\", r"\midrule"]
    lines.append("Full context & " + " & ".join(
        f"\\multicolumn{{{len(ratios)}}}{{c}}{{{100*m.get((s, 'full', 1.0), float('nan')):.1f}}}" for s, _ in syn)
        + r" \\")
    for fam, lab in MAIN:
        if fam in ("random", "truncate"):
            continue
        cells = []
        for s, _ in syn:
            for r in ratios:
                k = (s, fam, r)
                cells.append(fmt(m[k], sd[k], n[k]) if k in m else "--")
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Minimal-pair accuracy (\%): share of twin pairs for which the reader (Qwen2.5-1.5B) answers "
              r"\emph{both} questions correctly. The twins differ only in the target constraint (polarity, number, "
              r"date, group or condition asked about) and have different gold answers, so a reader that ignores "
              r"the constraint, or always answers the same, scores at most 50\% on yes/no pairs and near 0 on "
              r"number and date pairs.}",
              r"\label{tab:pairs}", r"\end{table}"]
    return "\n".join(lines)


def reader_table(res, main_df, ratios=(0.1, 0.2)):
    """Accuracy (mean over the four test sets) and synthetic pair accuracy for each reader size."""
    fams = [("full", "Full context"), ("llmlingua2_ft", "LLMLingua-2 (retr.)"),
            ("llmlingua2_q", "LLMLingua-2 (retr., +q)"), ("conkeep_base", "ConKeep-base"), ("conkeep_full", "ConKeep")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Mean acc.} & \multicolumn{2}{c}{Pair acc.} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Method & " + " & ".join(f"$r{{=}}{r:g}$" for r in ratios) + " & "
             + " & ".join(f"$r{{=}}{r:g}$" for r in ratios) + r" \\"]
    for sub, rname in READERS:
        raw = load_raw(res, sub)
        if raw.empty:
            continue
        if sub:  # larger readers: seed-0 compressors only, so that every method is matched
            raw = raw[raw["seed"].isin(["0", "-"])]
        lines += [r"\midrule", f"\\multicolumn{{5}}{{l}}{{\\textit{{Reader: {rname}}}}} \\\\"]
        pa = pair_acc(raw)
        nsets = raw["set"].nunique()
        for i, (fam, lab) in enumerate(fams):
            cells = []
            for r in ([1.0] * len(ratios) if fam == "full" else ratios):
                d = raw[(raw["family"] == fam) & (raw["ratio"] == r)]
                cells.append(f"{100*d.groupby('set')['acc'].mean().mean():.1f}" if d["set"].nunique() == nsets
                             else "--")
            for r in ([1.0] * len(ratios) if fam == "full" else ratios):
                d = pa[(pa["family"] == fam) & (pa["ratio"] == r)]
                cells.append(f"{100*d.groupby('set')['acc'].mean().mean():.1f}" if len(d) else "--")
            if fam == "full":
                cells = [f"\\multicolumn{{2}}{{c}}{{{cells[0]}}}", f"\\multicolumn{{2}}{{c}}{{{cells[2]}}}"]
            lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Effect of reader size. All readers see exactly the same compressed contexts. Mean acc.: "
              r"accuracy averaged over the four test sets; pair acc.: minimal-pair accuracy averaged over Syn-ID "
              r"and Syn-OOD. 1.5B reader: learned compressors averaged over 3 seeds (retrained LLMLingua-2: seed 0); "
              r"other readers: seed-0 compressors. 7B: $r{=}0.2$ only.}",
              r"\label{tab:readers}", r"\end{table}"]
    return "\n".join(lines)


if __name__ == "__main__":
    res, ov = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(ov, "tables"), exist_ok=True)
    os.makedirs(os.path.join(ov, "figures"), exist_ok=True)
    df = load(res)
    raw = load_raw(res)
    sig = significance(res)
    print(sig.to_string())
    v100 = os.path.exists(os.path.join(res, "efficiency_v100.csv"))
    eff = efficiency_v100_table(res, df) if v100 else efficiency_table(load_cost(res, df))
    tabs = [("main", main_table(df)), ("ablation", ablation_table(df)), ("efficiency", eff),
            ("pairs", pair_table(raw)), ("readers", reader_table(res, df))]
    res_long = os.path.join(res, "..", "results_long")
    if os.path.exists(os.path.join(res_long, "summary.csv")):
        tabs.append(("long", long_table(res_long)))
    for name, tex in tabs:
        with open(os.path.join(ov, "tables", f"{name}.tex"), "w") as f:
            f.write(tex + "\n")
    ratio_figure(df, os.path.join(ov, "figures", "acc_vs_ratio.pdf"))
    kind_figure(df, os.path.join(ov, "figures", "acc_by_kind.pdf"))
    crr_lam_figure(df, res, os.path.join(ov, "figures", "crr_lambda.pdf"))
    if v100:
        energy_figure_v100(df, res, os.path.join(ov, "figures", "acc_vs_energy.pdf"))
    else:
        energy_figure(df, os.path.join(ov, "figures", "acc_vs_energy.pdf"), cost=load_cost(res, df))
    print("wrote tables and figures to", ov)
