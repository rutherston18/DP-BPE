#!/usr/bin/env bash
# Re-run every standing SMILES experiment on real Loghub BGL logs, plus the
# strict DP check (clip C=1 + threshold, eps targeted up front, then audited).
#
#   UNIT=line|node   record unit (default line)
#   N=...            candidate records (default 20000; node level needs fewer)
#   PAR=...          concurrent single-tokenizer jobs (default 3)
#   PHASE=1|2|3      1 = independent runs, 2 = shadow attacks, 3 = matched
#                    vanilla controls at the realised sizes of phase-1 runs
#
# Everything runs inside a memory-capped systemd scope so an OOM kills one job,
# not the desktop. Failed jobs print FAILED and the suite carries on.
set -u; cd "$(dirname "$0")/.."
UNIT=${UNIT:-line}; N=${N:-20000}; PAR=${PAR:-3}; PHASE=${PHASE:-1}
HO=${HO:-2000}; MEM=${MEM:-4G}
P=.venv/bin/python
R="$P scripts/run_experiment.py --corpus bgl --record-unit $UNIT --n-records $N --n-heldout $HO --seed 0"
X="bgl-$UNIT"
JOBS=$(mktemp)
exec 3>&1 >"$JOBS"   # job lines go to the job file

if [ "$PHASE" = 1 ]; then
  # Exp 2/5: vocabulary-size curve, plain BPE, raw counts.
  for V in 1024 2048 4096 8192 16384 32768 65536; do
    echo "$R --vocab-size $V --clip-C 0 --attacks freq --workers 1 --tag $X-vcurve-V$V"
  done
  # Exp 3: clipping, no noise.
  for V in 4096 16384; do for C in 1 4; do
    echo "$R --vocab-size $V --clip-C $C --attacks freq --workers 1 --tag $X-clip-V$V-C$C"
  done; done
  # New: strict DP check. eps fixed in advance, b and tau derived for the MAX
  # number of merges; audited with the claimed delta. Both threshold variants.
  for V in 1024 4096; do for E in 1 2 4 8; do
    echo "$R --vocab-size $V --clip-C 1 --mechanism laplace_threshold --target-eps $E --target-delta 1e-6 --attacks freq --workers 1 --tag $X-dp-V$V-eps$E-fixedtau"
    echo "$R --vocab-size $V --clip-C 1 --mechanism laplace_threshold --noisy-threshold --target-eps $E --target-delta 1e-6 --attacks freq --workers 1 --tag $X-dp-V$V-eps$E-noisytau"
  done; done
  if [ "$UNIT" = line ]; then
    # Exp 4: iterative Laplace RNM at V=8192.
    for B in 0.25 0.5 1 2 5 10 25; do
      echo "$R --vocab-size 8192 --clip-C 1 --mechanism laplace --noise-b $B --attacks freq --workers 1 --tag $X-lap-V8192-b$B"
    done
    # Exp 6: iterative Laplace at large V, audited.
    for B in 1 5 25 100 500; do
      echo "$R --vocab-size 32768 --clip-C 1 --mechanism laplace --noise-b $B --attacks freq --workers 1 --tag $X-lapbig-V32768-b$B"
    done
    # Exp 8: Laplace + fixed threshold, the original sweep.
    for B in 1 5 25; do for TAU in 5 10 15 25 50 100 200; do
      echo "$R --vocab-size 32768 --clip-C 1 --mechanism laplace_threshold --noise-b $B --tau $TAU --attacks freq --workers 1 --tag $X-thr-V32768-b$B-tau$TAU"
    done; done
    # Exp 9: vocabulary expansion, public base = disjoint BGL lines.
    for E in 2 4 8 16; do
      echo "$P scripts/run_expansion.py --corpus bgl --record-unit line --n-records $N --n-heldout $HO --n-public 20000 --base-vocab 4096 --n-add 8192 --eps $E --per-record-cap 1 --delta 1e-6 --policy bigram --tag $X-vexp-cap1-eps$E"
    done
    echo "$P scripts/run_expansion.py --corpus bgl --record-unit line --n-records $N --n-heldout $HO --n-public 20000 --base-vocab 4096 --baseline-only --tag $X-vexp-BASELINE"
  fi
fi

if [ "$PHASE" = 2 ] && [ "$UNIT" = line ]; then
  # Exp 1: candidate-granularity positive control for Vocabulary Overlap.
  for G in 1 5 20 100 200; do
    echo "$R --vocab-size 4096 --n-shadows 32 --group-size $G --clip-C 0 --workers 4 --tag $X-gran-V4096-G$G"
  done
  # Exp 7: shadow-count scaling.
  for S in 16 32 64 128; do
    echo "$R --vocab-size 16384 --n-shadows $S --clip-C 0 --attacks shadow --workers 4 --tag $X-shadow-V16384-S$S"
  done
  PAR=1
fi

if [ "$PHASE" = 3 ]; then
  # Matched vanilla controls at every realised vocabulary size of the
  # threshold / DP runs: the mechanism only counts if it beats these.
  SIZES=$($P - "$X" <<'PY'
import json, glob, sys
x = sys.argv[1]; s = set()
for f in glob.glob(f"results/{x}-thr-*.json") + glob.glob(f"results/{x}-dp-*.json"):
    v = json.load(open(f))["utility"]["vocab_size"]
    if 256 < v < 30000: s.add(int(v))
print(" ".join(map(str, sorted(s))))
PY
)
  for V in $SIZES; do
    [ -f "results/$X-ctrl-V$V.json" ] && continue
    echo "$R --vocab-size $V --clip-C 0 --attacks freq --workers 1 --tag $X-ctrl-V$V"
  done
fi

exec >&3
echo "phase $PHASE unit $UNIT: $(wc -l < "$JOBS" 2>/dev/null || echo 0) jobs" >&2
# shellcheck disable=SC2002
systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
  bash -c "cat '$JOBS' | xargs -P $PAR -I{} sh -c '{} > /dev/null 2>&1 && echo \"OK   {}\" | sed \"s/.*--tag /OK   /\" || echo \"FAILED {}\" | sed \"s/.*--tag /FAILED /\"'" \
  < /dev/null
rm -f "$JOBS"
echo "SUITE PHASE $PHASE ($UNIT) DONE"
