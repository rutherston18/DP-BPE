#!/usr/bin/env bash
# Everything that did not finish, run strictly serially this time.
# Previous attempt had duplicate job trees thrashing 15GB of RAM.
set -e; cd "$(dirname "$0")/.."
P=.venv/bin/python
echo "########## A. finish the vocab curve with the attack that works ##########"
for V in 16384 32768; do
  $P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
    --vocab-size $V --n-shadows 32 --group-size 1 --clip-C 0 --workers 10 \
    --mechanism vanilla --seed 0 --tag "vcurve-V${V}" || echo "FAILED V=$V"
  echo
done
echo "########## B. clipping pair on logs (the only corpus where C bites) ##########"
for C in 0 1 4; do
  $P scripts/run_experiment.py --corpus logs --n-records 6000 --n-heldout 1000 \
    --vocab-size 4096 --n-shadows 32 --group-size 1 --clip-C $C \
    --log-repeats 5 --log-unique-rate 1.0 --workers 4 \
    --mechanism vanilla --seed 0 --tag "logs-N6000-C${C}" || echo "FAILED C=$C"
  echo
done
echo "########## C. naive Laplace DP-BPE baseline, swept over noise scale ##########"
for B in 0.25 0.5 1 2 5 10 25; do
  $P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
    --vocab-size 8192 --n-shadows 32 --group-size 1 --clip-C 1 --workers 10 \
    --mechanism laplace --noise-b $B --seed 0 --tag "lap-V8192-b${B}" || echo "FAILED b=$B"
  echo
done
echo "ALL REMAINING DONE"
