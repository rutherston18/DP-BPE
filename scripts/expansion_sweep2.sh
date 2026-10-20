#!/usr/bin/env bash
# Vocabulary expansion with bigram nomination + public prior, at the eps values
# where anything can actually clear the threshold. cap=1 minimises l0
# sensitivity and therefore tau, which is the binding constraint here.
set -e; cd "$(dirname "$0")/.."
P=.venv/bin/python
for EPS in 2 4 8 16; do
  $P scripts/run_expansion.py --base-vocab 4096 --n-add 8192 --eps $EPS \
    --per-record-cap 1 --delta 1e-6 --policy bigram \
    --tag "vexp2-cap1-eps${EPS}" || echo "FAILED eps=$EPS"
  echo
done
echo "EXPANSION SWEEP 2 DONE"
