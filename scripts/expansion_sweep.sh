#!/usr/bin/env bash
# Vocabulary expansion at full scale. The governing tension: tau scales with
# per_record_cap/eps, so a small cap buys a low threshold but nominates fewer
# candidates per record. Sweep both.
set -e; cd "$(dirname "$0")/.."
P=.venv/bin/python
echo "########## eps=0 control: public base vocabulary only ##########"
$P scripts/run_expansion.py --base-vocab 4096 --baseline-only --tag "vexp-BASELINE-4096" || true
echo
echo "########## expansion sweep ##########"
for CAP in 1 2 4 8; do
  for EPS in 1 4; do
    $P scripts/run_expansion.py --base-vocab 4096 --n-add 8192 \
      --eps $EPS --per-record-cap $CAP --delta 1e-6 \
      --tag "vexp-cap${CAP}-eps${EPS}" || echo "FAILED cap=$CAP eps=$EPS"
    echo
  done
done
echo "EXPANSION SWEEP DONE"
