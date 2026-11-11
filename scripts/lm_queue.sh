#!/usr/bin/env bash
# Run the LM yardstick (both protocols) for every tag in a file, after any
# running lm_eval finishes (the MPS device is shared, so one at a time).
#   bash scripts/lm_queue.sh TAGFILE [PROTOCOLS] [LM_SEED]
set -u; cd "$(dirname "$0")/.."
TAGS=$1; PROTOS=${2:-"compute data"}; SEED=${3:-0}
while pgrep -f "scripts/lm_eval.py" >/dev/null; do sleep 20; done
for P in $PROTOS; do
  xargs .venv/bin/python scripts/lm_eval.py --protocol "$P" --lm-seed "$SEED" < "$TAGS" 2>&1 | grep -v -i warn
done
echo "LM QUEUE DONE: $TAGS"
