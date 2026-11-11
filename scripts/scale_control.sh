#!/usr/bin/env bash
# Matched control for the report's scale claim (Figure 4): plain BPE at the
# batched trainer's realised vocabulary, on the SAME large corpus and split.
set -u; cd "$(dirname "$0")/.."
P=.venv/bin/python
nice -n 5 $P scripts/run_jobs.py results/scale_jobs1.txt 2
: > results/scale_jobs2.txt
for f in results/scale-*-batched-*.json; do
  tag=$(basename "$f" .json); V=$($P -c "import json,sys; print(json.load(open(sys.argv[1]))['utility']['vocab_size'])" "$f")
  cmd=$(grep -- "--tag $tag" results/scale_jobs1.txt | sed -E "s/--vocab-size [0-9]+ --mechanism batched --rounds 6 --k0 [0-9]+ --target-eps [0-9]+ --target-delta 1e-6/--vocab-size $V --clip-C 0 --mechanism vanilla/; s/--tag $tag/--tag ${tag/batched/plainctrl}/")
  echo "$cmd" >> results/scale_jobs2.txt
done
nice -n 5 $P scripts/run_jobs.py results/scale_jobs2.txt 2
echo SCALE CONTROL DONE
