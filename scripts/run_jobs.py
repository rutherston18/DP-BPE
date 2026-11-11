#!/usr/bin/env python
"""Run shell jobs (one per line of a file) in parallel; each must end in '--tag TAG'.
Logs go to results/logs/TAG.log. Replaces `xargs -P -I`, whose macOS version
cannot substitute long command lines."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd):
    tag = cmd.rsplit("--tag", 1)[-1].strip()
    log = ROOT / "results" / "logs" / f"{tag}.log"
    with open(log, "w") as f:
        r = subprocess.run(cmd, shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(("OK     " if r.returncode == 0 else "FAILED ") + tag, flush=True)
    return r.returncode


def main():
    jobs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    par = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(par) as ex:
        codes = list(ex.map(run, jobs))
    print(f"{sum(c == 0 for c in codes)}/{len(codes)} succeeded", flush=True)


if __name__ == "__main__":
    main()
