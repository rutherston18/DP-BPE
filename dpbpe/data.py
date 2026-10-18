"""Corpora for record-level experiments.

A *record* is the unit of privacy: the thing whose membership an adversary
tries to infer, and the thing the adjacency relation D ~ D \\ {r} removes.
For SMILES that is one molecule. For logs it is one log line.
"""
import csv
import hashlib
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def load_smiles(n=None, seed=0, path=None):
    """Load ZINC-250k SMILES strings. One molecule = one record."""
    path = Path(path) if path else RAW / "zinc250k.csv"
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            s = (row.get("smiles") or "").strip()
            if s:
                out.append(s)
    rng = random.Random(seed)
    rng.shuffle(out)
    return out[:n] if n else out


# A deliberately small set of templates: real logs are dominated by a handful of
# formats, which is exactly what creates the "boilerplate spike" of Obstacle 1 --
# one record can contribute many occurrences of the same pair.
_TEMPLATES = [
    'ts={ts} lvl=INFO  svc=auth    msg="login ok" user={uid} ip={ip} session={sid}',
    'ts={ts} lvl=WARN  svc=billing msg="retry charge" account={uid} amount={amt} ref={sid}',
    'ts={ts} lvl=ERROR svc=api     msg="upstream timeout" route=/v1/{route} trace={sid} ms={amt}',
    'ts={ts} lvl=INFO  svc=worker  msg="job complete" job={sid} queue={route} dur_ms={amt}',
]
_ROUTES = ["orders", "users", "invoices", "payments", "reports", "sessions"]


def make_synthetic_logs(n, seed=0, repeats=1, unique_id_rate=1.0):
    """Generate `n` synthetic log records.

    `repeats` controls internal repetition: each record is its line repeated
    `repeats` times, which drives up count_r(u,v) for that record's pairs and
    is the knob for stressing the clipping bound C.

    `unique_id_rate` is the fraction of records carrying a globally unique
    identifier. Those are the records a vocabulary can memorise verbatim, so
    this knob controls how much record-level signal exists to attack.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        tpl = _TEMPLATES[rng.randrange(len(_TEMPLATES))]
        if rng.random() < unique_id_rate:
            sid = hashlib.sha1(f"{seed}:{i}".encode()).hexdigest()[:12].upper()
            uid = f"U{hashlib.sha1(f'u{seed}:{i}'.encode()).hexdigest()[:8].upper()}"
        else:
            sid = f"SHARED{rng.randrange(50):03d}"
            uid = f"U{rng.randrange(200):05d}"
        line = tpl.format(
            ts=f"2026-10-{rng.randrange(1,29):02d}T{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}Z",
            uid=uid, sid=sid,
            ip=f"10.{rng.randrange(256)}.{rng.randrange(256)}.{rng.randrange(256)}",
            amt=rng.randrange(1, 10000),
            route=_ROUTES[rng.randrange(len(_ROUTES))],
        )
        out.append("\n".join([line] * repeats))
    return out


def get_corpus(name, n, seed=0, **kw):
    if name == "smiles":
        return load_smiles(n=n, seed=seed)
    if name == "logs":
        return make_synthetic_logs(n, seed=seed, **kw)
    raise ValueError(f"unknown corpus {name!r}")
