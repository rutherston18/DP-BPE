#!/usr/bin/env python
"""Run lm_eval jobs (one 'TAG flags...' per line) with N workers, in file order."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
par = int(sys.argv[2]) if len(sys.argv) > 2 else 3
def run(line):
    r = subprocess.run(f".venv/bin/python scripts/lm_eval.py {line}", shell=True, cwd=ROOT,
                       capture_output=True, text=True)
    out = [l for l in r.stdout.splitlines() if "bpb=" in l or "skip" in l]
    print((out[-1] if out else f"FAILED {line} {r.stderr[-300:]}"), flush=True)
with ThreadPoolExecutor(par) as ex:
    list(ex.map(run, lines))
print("LM POOL DONE", flush=True)
