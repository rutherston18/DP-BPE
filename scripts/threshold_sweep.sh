#!/usr/bin/env bash
# Thresholded partition-selection DP-BPE: admit (u,v) only when
#   count_C(u,v) + Lap(b) >= tau.
# Attacks ADMISSION rather than ranking, which Exp 4/6 identify as the actual
# leak. Expect the merge loop to stop early once nothing clears tau -- that
# shortfall is the utility cost AND it shrinks T, cutting the composition bill.
set -e; cd "$(dirname "$0")/.."
P=.venv/bin/python
for B in 1 5 25; do
  for TAU in 5 10 15 25 50 100 200; do
    $P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
      --vocab-size 32768 --group-size 1 --clip-C 1 --attacks freq --workers 2 \
      --mechanism laplace_threshold --noise-b $B --tau $TAU --seed 0 \
      --tag "thr-V32768-b${B}-tau${TAU}" || echo "FAILED b=$B tau=$TAU"
  done
done
echo "THRESHOLD SWEEP DONE"
