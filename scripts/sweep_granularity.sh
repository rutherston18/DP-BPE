#!/usr/bin/env bash
# Positive control + granularity sweep: at what candidate-unit size does
# tokenizer MIA stop working? G=1 is our record-level threat model;
# G=200 approximates Tong et al.'s corpus-slice setting.
set -e
cd "$(dirname "$0")/.."
N=${N:-20000}; V=${V:-4096}; S=${S:-32}
for G in 1 5 20 100 200; do
  .venv/bin/python scripts/run_experiment.py \
    --corpus smiles --n-records $N --n-heldout 2000 --vocab-size $V \
    --n-shadows $S --group-size $G --mechanism vanilla --seed 0 \
    --tag "gran-smiles-N${N}-V${V}-G${G}"
  echo
done
