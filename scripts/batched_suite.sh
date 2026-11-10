#!/usr/bin/env bash
# Batched DP-BPE (dpbpe/batched.py): final runs.
# Settings (R = 6 rounds, V_max = 8192, k0 = 64 / 256 / 16 for log lines /
# machines / molecules) were chosen on seed 0 (tags tune-batched-*); these
# runs use fresh seeds. Membership is by independent coins, so every run is
# also a valid one-run audit of the claimed (eps, 1e-6).
#
# Phase 1: the mechanism at eps = 1, 2, 4, 8.
# Phase 2: plain BPE stopped at the same realised vocabulary, same seed.
#   SEEDS="1 2 3"   PAR=... (default 6)   MEM=... (default 6G)
set -u; cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"1 2 3"}; PAR=${PAR:-6}; MEM=${MEM:-6G}
P=.venv/bin/python
COMMON="--attacks freq --workers 1 --group-size 1 --split bernoulli"
base() {  # base <corpus>: the data arguments for a corpus
  case "$1" in
    smiles)   echo "$P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 $COMMON" ;;
    bgl-line) echo "$P scripts/run_experiment.py --corpus bgl --record-unit line --n-records 20000 --n-heldout 2000 $COMMON" ;;
    bgl-node) echo "$P scripts/run_experiment.py --corpus bgl --record-unit node --n-records 4000 --n-heldout 1000 $COMMON" ;;
  esac
}
k0() { case "$1" in smiles) echo 16 ;; bgl-line) echo 64 ;; bgl-node) echo 256 ;; esac; }
run() {  # run <jobfile>
  systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
    bash -c "cat '$1' | xargs -P $PAR -I{} sh -c '{} > /dev/null 2>&1 && echo \"OK   {}\" | sed \"s/.*--tag /OK   /\" || echo \"FAILED {}\" | sed \"s/.*--tag /FAILED /\"'" \
    < /dev/null
}
emit() { local tag=$1; shift; [ -f "results/$tag.json" ] || echo "$* --tag $tag"; }

JOBS=$(mktemp)
for S in $SEEDS; do for C in bgl-line bgl-node smiles; do for E in 1 2 4 8; do
  emit "batched-$C-eps$E-seed$S" "$(base $C) --seed $S --vocab-size 8192 --mechanism batched --rounds 6 --k0 $(k0 $C) --target-eps $E --target-delta 1e-6"
done; done; done > "$JOBS"
echo "batched suite, phase 1: $(wc -l < "$JOBS") jobs" >&2
run "$JOBS"

for S in $SEEDS; do for C in bgl-line bgl-node smiles; do for E in 1 2 4 8; do
  V=$($P -c "import json,sys; print(json.load(open(sys.argv[1]))['utility']['vocab_size'])" "results/batched-$C-eps$E-seed$S.json" 2>/dev/null) || continue
  [ "$V" -gt 256 ] || continue
  emit "batchedctrl-$C-eps$E-seed$S" "$(base $C) --seed $S --vocab-size $V --clip-C 0 --mechanism vanilla"
done; done; done > "$JOBS"
echo "batched suite, phase 2 (matched plain controls): $(wc -l < "$JOBS") jobs" >&2
run "$JOBS"
rm -f "$JOBS"
echo "BATCHED SUITE DONE"
