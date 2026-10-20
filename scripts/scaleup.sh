#!/usr/bin/env bash
# Phase 0: regression check (the causal scorer was rewritten twice).
# Phase 1: worst-case leak -- push V until Frequency Estimation saturates.
#          Freq-Est needs NO shadow tokenizers, so --attacks freq trains one
#          tokenizer per config instead of 33.
# Phase 2: naive Laplace DP-BPE at the worst-case V, audited with Freq-Est.
# Phase 3: max shadow count, which can only help the shadow-based attacks.
set -e; cd "$(dirname "$0")/.."
P=.venv/bin/python
echo "########## PHASE 0: regression check (expect causal AUC ~0.5136) ##########"
$P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
  --vocab-size 4096 --n-shadows 32 --group-size 1 --clip-C 0 --workers 10 \
  --mechanism vanilla --seed 0 --tag "regress-V4096" || echo "FAILED regression"
echo
echo "########## PHASE 1: worst-case leak, vocab sweep (Freq-Est only) ##########"
for V in 16384 32768 65536 131072; do
  $P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
    --vocab-size $V --group-size 1 --clip-C 0 --attacks freq --workers 2 \
    --mechanism vanilla --seed 0 --tag "worst-V${V}" || echo "FAILED V=$V"
  echo
done
echo "########## PHASE 2: Laplace DP-BPE at worst-case V=32768 ##########"
for B in 0.5 1 2 5 10 25 100 500; do
  $P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
    --vocab-size 32768 --group-size 1 --clip-C 1 --attacks freq --workers 2 \
    --mechanism laplace --noise-b $B --seed 0 --tag "lapbig-V32768-b${B}" || echo "FAILED b=$B"
  echo
done
echo "########## PHASE 3: max shadows (helps only the shadow-based attacks) ##########"
$P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
  --vocab-size 16384 --n-shadows 128 --group-size 1 --clip-C 0 --workers 10 \
  --mechanism vanilla --seed 0 --tag "shadows128-V16384" || echo "FAILED S=128"
echo "SCALEUP DONE"
