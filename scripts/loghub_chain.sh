#!/usr/bin/env bash
# Runs after phase 1: line-level shadow attacks (phase 2), then matched
# vanilla controls (phase 3) for both units once their phase 1 is done.
cd "$(dirname "$0")/.."
L=results/loghub_logs
until grep -q "DONE" $L/line-phase1.log 2>/dev/null; do sleep 60; done
UNIT=line N=20000 MEM=4G PHASE=3 PAR=4 scripts/loghub_suite.sh > $L/line-phase3.log 2>&1
until grep -q "DONE" $L/node-phase1.log 2>/dev/null; do sleep 60; done
UNIT=line N=20000 MEM=5G PHASE=2 scripts/loghub_suite.sh > $L/line-phase2.log 2>&1 &
UNIT=node N=4000 HO=1000 MEM=2G PHASE=3 PAR=2 scripts/loghub_suite.sh > $L/node-phase3.log 2>&1
wait
echo ALL DONE > $L/ALL_DONE
