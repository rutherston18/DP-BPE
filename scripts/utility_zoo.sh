#!/usr/bin/env bash
# Tokenizer zoo for the utility study: every mechanism in the report, retrained
# with the same settings and saved (--save-tokenizer), so that the new utility
# metrics (scripts/utility_eval.py) and the LM yardstick (scripts/lm_eval.py)
# can score them. Training is deterministic given the seed, so these are the
# report's own tokenizers (checked: seed-1 runs reproduce the stored AUC/TPR).
#
#   SEEDS="1"  PAR=5  bash scripts/utility_zoo.sh [phase1|phase2]
# phase1: the mechanisms.  phase2: plain BPE at each batched run's realised V.
set -u; cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"1"}; PAR=${PAR:-5}; PHASE=${1:-phase1}
P=.venv/bin/python
COMMON="--attacks freq --workers 1 --group-size 1 --save-tokenizer"
base() {
  case "$1" in
    smiles)   echo "$P scripts/run_experiment.py --corpus smiles --n-records 20000 --n-heldout 2000 $COMMON" ;;
    bgl-line) echo "$P scripts/run_experiment.py --corpus bgl --record-unit line --n-records 20000 --n-heldout 2000 $COMMON" ;;
    bgl-node) echo "$P scripts/run_experiment.py --corpus bgl --record-unit node --n-records 4000 --n-heldout 1000 $COMMON" ;;
  esac
}
k0() { case "$1" in smiles) echo 16 ;; bgl-line) echo 64 ;; bgl-node) echo 256 ;; esac; }
emit() { local tag=$1; shift; [ -f "results/tokenizers/$tag.json" ] || echo "$* --tag $tag"; }

JOBS=$(mktemp)
if [ "$PHASE" = phase1 ]; then
for S in $SEEDS; do
  for C in smiles bgl-line; do
    for V in 512 768 1024 1536 2048 3072 4096 6144 8192 12288 16384 24576 32768; do
      emit "uz-$C-plain-V$V-seed$S" "$(base $C) --seed $S --vocab-size $V --clip-C 0 --mechanism vanilla"; done
    for V in 1024 4096 16384; do
      emit "uz-$C-clip1-V$V-seed$S" "$(base $C) --seed $S --vocab-size $V --clip-C 1 --mechanism vanilla"; done
    for B in 0.25 1 5 25; do
      emit "uz-$C-lap-V8192-b$B-seed$S" "$(base $C) --seed $S --vocab-size 8192 --clip-C 1 --mechanism laplace --noise-b $B"; done
    emit "uz-$C-lap-V32768-b500-seed$S" "$(base $C) --seed $S --vocab-size 32768 --clip-C 1 --mechanism laplace --noise-b 500"
    for T in 10 15 25 50 100; do
      emit "uz-$C-thr-tau$T-seed$S" "$(base $C) --seed $S --vocab-size 32768 --clip-C 1 --mechanism laplace_threshold --noise-b 1 --tau $T"; done
    for E in 1 2 4 8; do
      emit "uz-$C-batched-eps$E-seed$S" "$(base $C) --seed $S --vocab-size 8192 --split bernoulli --mechanism batched --rounds 6 --k0 $(k0 $C) --target-eps $E --target-delta 1e-6"; done
  done
  for E in 1 2 4 8; do
    emit "uz-bgl-line-noisythr-eps$E-seed$S" "$(base bgl-line) --seed $S --vocab-size 1024 --clip-C 1 --mechanism laplace_threshold --noisy-threshold --target-eps $E --target-delta 1e-6"; done
  for V in 1024 4096 8192 16384; do
    emit "uz-bgl-node-plain-V$V-seed$S" "$(base bgl-node) --seed $S --vocab-size $V --clip-C 0 --mechanism vanilla"; done
  for V in 4096 16384; do
    emit "uz-bgl-node-clip1-V$V-seed$S" "$(base bgl-node) --seed $S --vocab-size $V --clip-C 1 --mechanism vanilla"; done
  for E in 1 8; do
    emit "uz-bgl-node-batched-eps$E-seed$S" "$(base bgl-node) --seed $S --vocab-size 8192 --split bernoulli --mechanism batched --rounds 6 --k0 256 --target-eps $E --target-delta 1e-6"; done
done > "$JOBS"
else
for S in $SEEDS; do for C in smiles bgl-line bgl-node; do for E in 1 2 4 8; do
  f="results/uz-$C-batched-eps$E-seed$S.json"; [ -f "$f" ] || continue
  V=$($P -c "import json,sys; print(json.load(open(sys.argv[1]))['utility']['vocab_size'])" "$f")
  [ "$V" -gt 256 ] || continue
  emit "uz-$C-plainctrl-eps$E-seed$S" "$(base $C) --seed $S --vocab-size $V --split bernoulli --clip-C 0 --mechanism vanilla"
done; done; done > "$JOBS"
fi
echo "utility zoo $PHASE: $(wc -l < "$JOBS") jobs, $PAR in parallel" >&2
$P scripts/run_jobs.py "$JOBS" "$PAR"
rm -f "$JOBS"
echo "UTILITY ZOO $PHASE DONE"
