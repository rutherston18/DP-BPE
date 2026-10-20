#!/usr/bin/env bash
# The naive DP-BPE baseline: iterative Laplace report-noisy-max over merge
# selection, swept over the noise scale b.
#
# Reported against b rather than epsilon on purpose. Basic/advanced composition
# over T~7900 merges give vacuous epsilon at any usable b, so epsilon is an
# annotation here, not the independent variable. What the sweep actually
# measures is the empirical privacy/utility curve, plus the b -> infinity
# endpoint (random merges), which bounds how much compression any mechanism
# can possibly preserve.
#
# Audited with Frequency Estimation, the only attack that reads non-chance on
# undefended data at record level (AUC 0.7148 at V=8192).
set -e; cd "$(dirname "$0")/.."
while pgrep -f "[v]curve.sh" >/dev/null 2>&1 || pgrep -f "[l]ogs_clip.sh" >/dev/null 2>&1; do sleep 15; done
for B in 0.25 0.5 1 2 5 10 25; do
  .venv/bin/python scripts/run_experiment.py --corpus smiles --n-records 20000 \
    --n-heldout 2000 --vocab-size 8192 --n-shadows 32 --group-size 1 \
    --clip-C 1 --mechanism laplace --noise-b $B --seed 0 \
    --tag "lap-smiles-V8192-b${B}"
  echo
done
