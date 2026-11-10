#!/usr/bin/env bash
# Corpus-size sweep: plain BPE at a fixed vocabulary size, growing candidate pool.
# Tests the scaling claim that leakage depends on how many records support the
# last merges, and that this support grows in proportion to the corpus.
#   PAR=...  concurrent jobs (default 2)    MEM=...  memory cap (default 5G)
set -u; cd "$(dirname "$0")/.."
PAR=${PAR:-2}; MEM=${MEM:-5G}; SEED=${SEED:-0}
P=.venv/bin/python
COMMON="--attacks freq --workers 1 --group-size 1 --clip-C 0 --n-heldout 2000 --seed $SEED"
# build the larger BGL sample once so parallel jobs do not race on the cache
$P - "$SEED" <<'PY'
import sys
sys.path.insert(0, ".")
from dpbpe import data
data.get_corpus("bgl", 82000, seed=int(sys.argv[1]), unit="line", lines_per_node=8, max_line_bytes=512, node_id="keep")
PY
JOBS=$(mktemp)
emit() { local tag=$1; shift; [ -f "results/$tag.json" ] || echo "$* --tag $tag"; }
{
  for N in 5000 10000 20000 40000 80000 160000; do for V in 8192 16384; do
    emit "nsweep-smiles-N$N-V$V-seed$SEED" "$P scripts/run_experiment.py --corpus smiles --n-records $N --vocab-size $V $COMMON"
  done; done
  for N in 5000 10000 20000 40000 80000; do for V in 16384 32768; do
    emit "nsweep-bgl-line-N$N-V$V-seed$SEED" "$P scripts/run_experiment.py --corpus bgl --record-unit line --n-records $N --vocab-size $V $COMMON"
  done; done
} > "$JOBS"
echo "N sweep: $(wc -l < "$JOBS") jobs" >&2
systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
  bash -c "cat '$JOBS' | xargs -P $PAR -I{} sh -c '{} > /dev/null 2>&1 && echo \"OK   {}\" | sed \"s/.*--tag /OK   /\" || echo \"FAILED {}\" | sed \"s/.*--tag /FAILED /\"'" \
  < /dev/null
rm -f "$JOBS"
echo "N SWEEP DONE"
