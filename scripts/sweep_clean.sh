#!/usr/bin/env bash
# Clean, internally consistent sweep (single code version throughout).
#  A) granularity: where does tokenizer MIA switch on?
#  B) vocab size at record level: Tong et al. find larger vocab => more
#     vulnerable. Our merge frontier is supported by only 4 records at V=4096;
#     raising V should drive that toward 1, where a single record alone
#     creates tokens. If record-level leakage exists anywhere, it is here.
set -e
cd "$(dirname "$0")/.."
N=20000; S=32
echo "########## A: granularity sweep (V=4096) ##########"
for G in 1 2 5 20 50 100 200; do
  .venv/bin/python scripts/run_experiment.py --corpus smiles --n-records $N \
    --n-heldout 2000 --vocab-size 4096 --n-shadows $S --group-size $G \
    --clip-C 0 --mechanism vanilla --seed 0 --tag "clean-gran-G${G}"
  echo
done
echo "########## B: vocab-size sweep at record level (G=1) ##########"
for V in 8192 16384 32768; do
  .venv/bin/python scripts/run_experiment.py --corpus smiles --n-records $N \
    --n-heldout 2000 --vocab-size $V --n-shadows $S --group-size 1 \
    --clip-C 0 --mechanism vanilla --seed 0 --tag "clean-vocab-V${V}"
  echo
done
