#!/usr/bin/env bash
# Planted-secret test on BGL node records: does a small vocabulary protect a
# secret that one record repeats r times, or does it take clipping / DP?
# Each run plants 40 records per r, each with its own random 8-char secret.
#
#   PAR=...  concurrent jobs (default 4)    MEM=...  memory cap (default 4G)
set -u; cd "$(dirname "$0")/.."
PAR=${PAR:-4}; MEM=${MEM:-4G}
P=.venv/bin/python
R="$P scripts/run_experiment.py --corpus bgl --record-unit node --n-records 4000 --n-heldout 1000 --seed 0 --attacks freq --workers 1 --canary-r 1,2,4,8,16,32,64,128,256 --canaries-per-r 40"
X=bgl-node-canary
JOBS=$(mktemp)
{
  for V in 1024 4096 16384; do echo "$R --vocab-size $V --clip-C 0 --tag $X-V$V-C0"; done
  for V in 4096 16384; do echo "$R --vocab-size $V --clip-C 1 --tag $X-V$V-C1"; done
  echo "$R --vocab-size 16384 --clip-C 4 --tag $X-V16384-C4"
  for V in 1024 4096; do
    echo "$R --vocab-size $V --clip-C 1 --mechanism laplace_threshold --noisy-threshold --target-eps 8 --target-delta 1e-6 --tag $X-V$V-dp-eps8"
  done
} > "$JOBS"
echo "canary suite: $(wc -l < "$JOBS") jobs" >&2
systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
  bash -c "cat '$JOBS' | xargs -P $PAR -I{} sh -c '{} > /dev/null 2>&1 && echo \"OK   {}\" | sed \"s/.*--tag /OK   /\" || echo \"FAILED {}\" | sed \"s/.*--tag /FAILED /\"'" \
  < /dev/null
rm -f "$JOBS"
echo "CANARY SUITE DONE"
