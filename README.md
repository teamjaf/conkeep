# ConKeep: Semantic Constraint-Preserving Context Compression

Code, data and results for the paper
**"Semantic Constraint-Preserving Context Compression for Large Language Models"**
(under review at the EMC² workshop, AAAI 2027).

Context compression can delete the words that decide what a passage means: dropping *not*, *unless* or a
number can reverse a rule. ConKeep is a 14M-parameter, question-aware compressor (ELECTRA-small) with

- a rule-based **constraint tagger** that marks negations, exceptions, quantities and time limits as short spans;
- **constraint-type embeddings** added to the input of every tagged word;
- a **constraint-weighted loss** (BCE, tagged words weighted by λ = 3);
- **span-protected decoding**: a greedy solution of a 0/1 knapsack over spans and single words that never
  splits a span, with a provable approximation bound (Proposition 1 in the paper).

The paper also introduces the **Constraint Preservation Index (CPI)**, which credits a constraint only if it
survives whole together with the words it applies to.

## Layout

```
src/ccc/
  tagger.py                rule-based constraint tagger (NEG / EXC / QTY / TIME spans)
  synth.py                 ConstraintQA-Syn generator (ID + OOD domains, gold keep labels, minimal pairs)
  squad.py, squad_long.py  SQuAD-C test set, silver training labels, SQuAD-C-Long
  condaqa.py               CondaQA yes/no subset with annotated negation cues
  prepare_data.py          builds everything into data/
  model.py                 ConKeep: ELECTRA-small token classifier + constraint-type embeddings
  train.py                 training (variants: base / full / noemb / noweight / ll2 / ll2q)
  compressors.py           baselines (truncation, random, BM25, BM25 + spans, Selective Context,
                           LongLLMLingua, LLMLingua-2) and ConKeep with span-protected decoding
  reader.py                reader LLM, answer scoring, NVML energy meter
  evaluate.py, fast_eval.py  compressors x keep ratios x test sets -> results/summary.csv; cost study
  reread.py                re-read the saved compressed contexts with another reader
  intrinsic.py, lam_sweep.py reader-free CRR and the lambda sweep
  structural.py            CPI, strict CPI and irrelevant constraint survival -> results/structural.csv
  make_report.py, make_structural_tables.py  LaTeX tables and figures
scripts/
  run_all.sh               end-to-end pipeline on one GPU (data, training, evaluation, report)
  run_fast.sh              evaluation only, phase by phase
  cluster_setup.sh, slurm_*.slurm  the same runs on a SLURM GPU cluster (V100 cost study)
tests/                     pytest suite (runs on a CPU in seconds)
data/                      generated datasets (jsonl): ConstraintQA-Syn ID/OOD, SQuAD-C, SQuAD-C-Long, CondaQA
results/, results_long/    result tables behind every number in the paper
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                 # pick the CUDA build you need from pytorch.org
pip install -r requirements.txt
```

## Tests

```bash
pip install pytest
pytest -q
```

The suite checks, without a GPU or any model download:

- **tagger**: the spans quoted in the paper, including the cases where fixed windows fall short; spans never
  overlap, and the longest span on every test set is L = 5;
- **decoding**: a span is never split, the word budget is respected, and the greedy value is at least
  (1 − L/k)/(L + 1) of the brute-force optimum on random instances (Proposition 1);
- **CPI**: whole-constraint and scope credit, strict CPI, irrelevant constraint survival, and the alignment
  used to rebuild keep masks from compressed text;
- **paper numbers**: headline accuracy, CPI and cost figures recomputed from `results/`.

## Reproducing the experiments

```bash
bash scripts/run_all.sh            # PY=/path/to/python to choose an interpreter
```

Steps that already have outputs are skipped, so the script can be re-run after an interruption. Each ConKeep
model trains in about four minutes on a 6 GB laptop GPU; the full grid with the 1.5B reader takes several
hours. The larger readers (Qwen2.5-3B/7B in 4-bit, Phi-3.5-mini) and the V100 cost study use the SLURM
scripts. CPI and the extra tables are computed from the saved compressed contexts:

```bash
PYTHONPATH=src python -m ccc.structural
PYTHONPATH=src python -m ccc.make_structural_tables report/tables
```

Trained checkpoints and the per-example compressed contexts (`results/ctx_*.jsonl`, about 240 MB) are not
included; `run_all.sh` regenerates them.

## Data

`data/` contains the generated ConstraintQA-Syn sets and subsets derived from
[SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) and [CondaQA](https://github.com/AbhilashaRavichander/CondaQA).
The derived subsets remain under the licences of the original datasets; please cite them if you use these files.
