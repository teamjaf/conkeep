#!/bin/bash
# Fast v2 evaluation, one GPU job at a time: compress -> read -> cost pass -> lambda sweep -> larger readers.
cd "$(dirname "$0")/../src"
PY=${PY:-python}
"$PY" -W ignore -m ccc.fast_eval --phase compress || exit 1
"$PY" -W ignore -m ccc.fast_eval --phase read || exit 1
"$PY" -W ignore -m ccc.fast_eval --phase eff || exit 1
[ -f ../results/lam_sweep.csv ] || "$PY" -W ignore -m ccc.lam_sweep || exit 1
"$PY" -W ignore -m ccc.reread --reader Qwen/Qwen2.5-3B-Instruct --bits 4 --tag qwen3b --bs 32 --ratios 0.1,0.2,1.0 \
  --methods '^(full|llmlingua2|llmlingua2_ft_s0|conkeep_base_s0|conkeep_full_s0)$' || exit 1
"$PY" -W ignore -m ccc.reread --reader Qwen/Qwen2.5-7B-Instruct --bits 4 --cpu_embed --tag qwen7b --bs 16 --ratios 0.2,1.0 \
  --methods '^(full|llmlingua2_ft_s0|conkeep_base_s0|conkeep_full_s0)$' || exit 1
echo FAST_DONE
