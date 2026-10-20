#!/usr/bin/env bash
# Complete the vocab-size curve at record level with the attack that works.
# Mechanism under test: as V rises the merge frontier count falls (4 -> 2 -> 1),
# so one record becomes a larger share of the support for the last merges.
set -e; cd "$(dirname "$0")/.."
while pgrep -f "decisive\.sh" >/dev/null 2>&1; do sleep 15; done
for V in 16384 32768; do
  .venv/bin/python scripts/run_experiment.py --corpus smiles --n-records 20000 \
    --n-heldout 2000 --vocab-size $V --n-shadows 32 --group-size 1 --clip-C 0 \
    --mechanism vanilla --seed 0 --tag "vcurve-V${V}"
  echo
done
