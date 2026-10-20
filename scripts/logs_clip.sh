#!/usr/bin/env bash
# The clipping pair. Logs with repeats=5 put a unique identifier five times
# inside ONE record, so its raw frequency can clear the merge frontier on that
# record's strength alone -- the Obstacle-1 boilerplate spike. C=1 collapses
# that contribution to 1 with no noise at all.
# Scaled to N=6000 / 4 workers: 558-byte records cost ~12x the memory of SMILES
# per record, and 20k x 12 workers OOMed the box.
set -e; cd "$(dirname "$0")/.."
while pgrep -f "vcurve\.sh" >/dev/null 2>&1; do sleep 15; done
for C in 0 1 4; do
  .venv/bin/python scripts/run_experiment.py --corpus logs --n-records 6000 \
    --n-heldout 1000 --vocab-size 4096 --n-shadows 32 --group-size 1 \
    --clip-C $C --log-repeats 5 --log-unique-rate 1.0 --workers 4 \
    --mechanism vanilla --seed 0 --tag "logs-G1-C${C}"
  echo
done
