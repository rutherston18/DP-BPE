#!/usr/bin/env bash
# Thresholding caps how large the vocabulary can grow. Comparing its
# bytes/token against V=32768 vanilla therefore conflates "the mechanism hurts
# the tokenizer" with "the tokenizer is smaller". These controls are vanilla
# BPE at the REALISED sizes the thresholded runs reached.
set -e; cd "$(dirname "$0")/.."
P=.venv/bin/python
while ps -eo args --no-headers | grep -q "[t]hreshold_sweep"; do sleep 20; done
SIZES=$($P - <<'PY'
import json, glob, os
sizes=set()
for f in glob.glob('results/thr-V32768-*.json'):
    d=json.load(open(f))
    v=d.get('utility',{}).get('vocab_size')
    if v and v < 30000: sizes.add(int(v))
print(" ".join(str(s) for s in sorted(sizes)))
PY
)
echo "matched vanilla controls at: $SIZES"
for V in $SIZES; do
  $P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 \
    --vocab-size $V --group-size 1 --clip-C 0 --attacks freq --workers 2 \
    --mechanism vanilla --seed 0 --tag "ctrl-vanilla-V${V}" || echo "FAILED V=$V"
done
echo "MATCHED CONTROLS DONE"
