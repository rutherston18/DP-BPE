#!/usr/bin/env bash
# Re-run the headline configurations on extra seeds so every reported number
# gets a mean and a spread. A seed changes the sampled records, the
# member/non-member split and the mechanism noise. Seed 0 is the original run.
#
#   SEEDS="1 2 3 4"   seeds to run          PAR=...  concurrent jobs (default 6)
#   MEM=...           memory cap for the whole suite (default 6G)
#
# Jobs are ordered seed by seed, so stopping early still leaves complete seeds.
# Existing result files are skipped, so the suite can be restarted.
set -u; cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"1 2 3 4"}; PAR=${PAR:-6}; MEM=${MEM:-6G}
P=.venv/bin/python
COMMON="--attacks freq --workers 1 --group-size 1"
SM="$P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 $COMMON"
LI="$P scripts/run_experiment.py --corpus bgl --record-unit line --n-records 20000 --n-heldout 2000 $COMMON"
NO="$P scripts/run_experiment.py --corpus bgl --record-unit node --n-records 4000 --n-heldout 1000 $COMMON"
DP="--clip-C 1 --mechanism laplace_threshold --noisy-threshold --target-eps 8 --target-delta 1e-6"
CAN="--canary-r 1,2,4,8,16,32,64,128,256 --canaries-per-r 40"

# Build each seed's BGL sample once, up front, so parallel jobs never race on
# the cache file.
for S in $SEEDS; do
  $P - "$S" <<'PY'
import sys
sys.path.insert(0, ".")
from dpbpe import data
s = int(sys.argv[1])
data.get_corpus("bgl", 22000, seed=s, unit="line", lines_per_node=8, max_line_bytes=512, node_id="keep")
data.get_corpus("bgl", 5000, seed=s, unit="node", lines_per_node=8, max_line_bytes=512, node_id="keep")
print(f"bgl cache ready for seed {s}", flush=True)
PY
done

JOBS=$(mktemp)
emit() {  # emit <tag> <command...>: skip jobs whose result already exists
  local tag=$1; shift
  [ -f "results/$tag.json" ] || echo "$* --tag $tag"
}
for S in $SEEDS; do
  X="seed$S"
  # Vocabulary-size curve, plain BPE, raw counts (Exp 2/5).
  for V in 4096 8192 16384 32768; do
    emit "$X-smiles-vcurve-V$V"   "$SM --seed $S --vocab-size $V --clip-C 0"
    emit "$X-bgl-line-vcurve-V$V" "$LI --seed $S --vocab-size $V --clip-C 0"
  done
  for V in 4096 8192 16384; do
    emit "$X-bgl-node-vcurve-V$V" "$NO --seed $S --vocab-size $V --clip-C 0"
  done
  # Laplace on every merge: the audited configuration (Exp 6) and the two ends
  # of the noise sweep (Exp 4).
  emit "$X-smiles-lapbig-V32768-b500"   "$SM --seed $S --vocab-size 32768 --clip-C 1 --mechanism laplace --noise-b 500"
  emit "$X-bgl-line-lapbig-V32768-b500" "$LI --seed $S --vocab-size 32768 --clip-C 1 --mechanism laplace --noise-b 500"
  for B in 0.25 25; do
    emit "$X-smiles-lap-V8192-b$B"   "$SM --seed $S --vocab-size 8192 --clip-C 1 --mechanism laplace --noise-b $B"
    emit "$X-bgl-line-lap-V8192-b$B" "$LI --seed $S --vocab-size 8192 --clip-C 1 --mechanism laplace --noise-b $B"
  done
  # Clipping at machine level, without planted secrets.
  for V in 4096 16384; do
    emit "$X-bgl-node-clip-V$V-C1" "$NO --seed $S --vocab-size $V --clip-C 1"
  done
  # Planted-secret test: plain vs clipped at the same vocabulary size.
  for V in 4096 16384; do for C in 0 1; do
    emit "$X-bgl-node-canary-V$V-C$C" "$NO --seed $S --vocab-size $V --clip-C $C $CAN"
  done; done
  # The mechanism with a proof (noisy threshold), eps = 8.
  emit "$X-bgl-line-dp-V1024-eps8-noisytau" "$LI --seed $S --vocab-size 1024 $DP"
  emit "$X-bgl-node-dp-V1024-eps8-noisytau" "$NO --seed $S --vocab-size 1024 $DP"
done > "$JOBS"

echo "seed suite: $(wc -l < "$JOBS") jobs, PAR=$PAR, MEM=$MEM" >&2
systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
  bash -c "cat '$JOBS' | xargs -P $PAR -I{} sh -c '{} > /dev/null 2>&1 && echo \"OK   {}\" | sed \"s/.*--tag /OK   /\" || echo \"FAILED {}\" | sed \"s/.*--tag /FAILED /\"'" \
  < /dev/null
rm -f "$JOBS"
echo "SEED SUITE DONE"
