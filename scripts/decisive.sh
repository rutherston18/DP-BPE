#!/usr/bin/env bash
# The two tests that can overturn the record-level null, plus the clipping pair.
set -e
cd "$(dirname "$0")/.."
P=.venv/bin/python

echo "########## 1. SMILES, record level, ALL FOUR attacks ##########"
for V in 4096 8192; do
  $P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
    --vocab-size $V --n-shadows 32 --group-size 1 --clip-C 0 \
    --mechanism vanilla --seed 0 --tag "dec-smiles-G1-V${V}"
  echo
done

echo "########## 2. LOGS with internal repetition (boilerplate spike) ##########"
# repeats=5 puts a unique identifier 5x inside ONE record, so its raw frequency
# clears the merge frontier and BPE can memorise it verbatim. This is where
# record-level leakage MUST exist if it exists anywhere.
echo "--- 2a. vanilla, raw frequency (C=0): expect leakage ---"
$P scripts/run_experiment.py --corpus logs --n-records 20000 --n-heldout 2000 \
  --vocab-size 4096 --n-shadows 32 --group-size 1 --clip-C 0 \
  --log-repeats 5 --log-unique-rate 1.0 \
  --mechanism vanilla --seed 0 --tag "dec-logs-G1-C0"
echo
echo "--- 2b. contribution bounding C=1, NO noise: expect the leak to close ---"
$P scripts/run_experiment.py --corpus logs --n-records 20000 --n-heldout 2000 \
  --vocab-size 4096 --n-shadows 32 --group-size 1 --clip-C 1 \
  --log-repeats 5 --log-unique-rate 1.0 \
  --mechanism vanilla --seed 0 --tag "dec-logs-G1-C1"
