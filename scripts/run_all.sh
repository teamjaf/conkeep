#!/usr/bin/env bash
# Reproduce every number in the paper. Run from the repo root: bash scripts/run_all.sh
# Steps that already have outputs are skipped, so the script can be re-run after an interruption.
set -e
PY=${PY:-python}
[ -e "$PY" ] && PY=$(realpath "$PY")
cd "$(dirname "$0")/../src"
export PYTHONUNBUFFERED=1
[ -f ../data/condaqa_test.jsonl ] || "$PY" -m ccc.prepare_data ../data
for s in 0 1 2; do
  for v in base full noemb noweight; do
    [ -f ../checkpoints/conkeep_${v}_s$s/model.pt ] || "$PY" -m ccc.train --variant $v --seed $s
  done
done
[ -f ../checkpoints/conkeep_ll2_s0/model.pt ] || "$PY" -m ccc.train --variant ll2 --seed 0 --bs 16
"$PY" -m ccc.evaluate --seeds 0,1,2 --n 600 --resume
[ -f ../results/lam_sweep.csv ] || "$PY" -m ccc.lam_sweep
[ -f ../results/reader_qwen3b/summary.csv ] || "$PY" -m ccc.reread --reader Qwen/Qwen2.5-3B-Instruct --bits 4 --tag qwen3b --bs 32
[ -f ../results/reader_qwen7b/summary.csv ] || "$PY" -m ccc.reread --reader Qwen/Qwen2.5-7B-Instruct --bits 4 --cpu_embed --tag qwen7b --bs 16     --methods '^(full|bm25|llmlingua2|llmlingua2_ft_s0|conkeep_base_s0|conkeep_full_s0)$'
"$PY" -m ccc.make_report ../results ../report
echo PIPELINE_DONE
