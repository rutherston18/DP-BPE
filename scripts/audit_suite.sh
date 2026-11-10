#!/usr/bin/env bash
# One-run audit (Steinke, Nasr, Jagielski 2023) of the claimed epsilon.
# Membership is assigned by independent fair coins (--split bernoulli), which
# is what makes a single training run a statistically valid audit.
#
#   - Laplace on every merge at V=32768, growing noise: the naive accountant's
#     claim falls with b, the audited lower bound should not.
#   - The noisy-threshold mechanism at eps=8: should never be refuted.
#
#   SEEDS="0 1 2"   BS="500 2000 100" (noise scales; "" for none)   EPS="8" (noisy-threshold targets; "" for none)   PAR=... (default 3)   MEM=... (default 4G)
set -u; cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"0 1 2"}; PAR=${PAR:-3}; MEM=${MEM:-4G}
P=.venv/bin/python
COMMON="--attacks freq --workers 1 --group-size 1 --split bernoulli"
SM="$P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 $COMMON"
LI="$P scripts/run_experiment.py --corpus bgl --record-unit line --n-records 20000 --n-heldout 2000 $COMMON"
NO="$P scripts/run_experiment.py --corpus bgl --record-unit node --n-records 4000 --n-heldout 1000 $COMMON"
DP="--clip-C 1 --mechanism laplace_threshold --noisy-threshold --target-delta 1e-6"
JOBS=$(mktemp)
emit() { local tag=$1; shift; [ -f "results/$tag.json" ] || echo "$* --tag $tag"; }
for S in $SEEDS; do
  for B in ${BS-500 2000 100}; do
    emit "audit1run-smiles-lapbig-V32768-b$B-seed$S"   "$SM --seed $S --vocab-size 32768 --clip-C 1 --mechanism laplace --noise-b $B"
    emit "audit1run-bgl-line-lapbig-V32768-b$B-seed$S" "$LI --seed $S --vocab-size 32768 --clip-C 1 --mechanism laplace --noise-b $B"
  done
  for E in ${EPS-8}; do
    emit "audit1run-bgl-line-dp-V1024-eps$E-noisytau-seed$S" "$LI --seed $S --vocab-size 1024 $DP --target-eps $E"
    emit "audit1run-bgl-node-dp-V1024-eps$E-noisytau-seed$S" "$NO --seed $S --vocab-size 1024 $DP --target-eps $E"
  done
done > "$JOBS"
echo "audit suite: $(wc -l < "$JOBS") jobs, PAR=$PAR, MEM=$MEM" >&2
systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
  bash -c "cat '$JOBS' | xargs -P $PAR -I{} sh -c '{} > /dev/null 2>&1 && echo \"OK   {}\" | sed \"s/.*--tag /OK   /\" || echo \"FAILED {}\" | sed \"s/.*--tag /FAILED /\"'" \
  < /dev/null
rm -f "$JOBS"
echo "AUDIT SUITE DONE"
