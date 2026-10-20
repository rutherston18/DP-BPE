#!/usr/bin/env bash
# Does the shadow count explain the weak record-level Vocabulary Overlap result?
# Freq-Est is omitted: it uses no shadows, so it is constant at 0.8111 here.
set -e; cd "$(dirname "$0")/.."
for S in 16 32 64; do
  .venv/bin/python scripts/run_experiment.py --corpus smiles --n-records 20000 \
    --n-heldout 2000 --vocab-size 16384 --n-shadows $S --group-size 1 \
    --clip-C 0 --attacks shadow --workers 10 --mechanism vanilla --seed 0 \
    --tag "shadowsweep-V16384-S${S}" || echo "FAILED S=$S"
  echo
done
echo "SHADOW SWEEP DONE"
