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


LOGHUB = RAW / "loghub"
BGL_POOL = 60000


def _bgl_message(line, max_line_bytes):
    """Drop BGL's first field (the anomaly label added by the dataset authors,
    not part of the log) and cap the line at `max_line_bytes`. The cap is a
    public, data-independent bound on record length, which the DP accounting
    needs: a record of L bytes can introduce at most L-1 new byte pairs."""
    msg = line.rstrip("\n").split(" ", 1)[-1]
    return msg.encode("utf-8")[:max_line_bytes].decode("utf-8", "ignore")


def _node_id_once(rec):
    """Keep a node record's machine ID at its first occurrence only. Every BGL
    line names its node twice, so an 8-line record repeats a string unique to
    that record 16 times; this removes the repetition but not the ID."""
    nid = rec.split(None, 3)[2]
    i = rec.find(nid) + len(nid)
    return rec[:i] + rec[i:].replace(nid, "")


def load_bgl(n, seed=0, unit="line", lines_per_node=8, max_line_bytes=512, path=None,
             node_id="keep"):
    """Real BGL supercomputer logs from Loghub (Zenodo 8196385, CC-BY-4.0).

    unit="line": one log line = one record (directly comparable to SMILES).
    unit="node": one machine = one record, built from `lines_per_node` of that
                 node's lines drawn uniformly at random, kept in time order.
                 Only nodes with at least that many lines are eligible.
    node_id="once" (node unit only) is an ablation: see `_node_id_once`.

    Streams the 743 MB file twice instead of loading it, and caches the drawn
    sample, because a full in-memory node grouping costs ~1.5 GB.
    """
    recs = _load_bgl_raw(n, seed, unit, lines_per_node, max_line_bytes, path)
    if node_id == "once" and unit == "node":
        recs = [_node_id_once(r) for r in recs]
    return recs


def _load_bgl_raw(n, seed, unit, lines_per_node, max_line_bytes, path):
    # Always draw the same fixed-size pool and slice it, so runs that ask for
    # different n (e.g. the expansion run's extra public slice) see the same
    # records in the same order.
    pool = max(n, BGL_POOL)
    path = Path(path) if path else LOGHUB / "BGL.log"
    cache = LOGHUB / "cache" / (f"bgl-{unit}-pool{pool}-seed{seed}-L{max_line_bytes}"
                                + (f"-K{lines_per_node}" if unit == "node" else "") + ".txt")
    if cache.exists():
        recs = cache.read_text().split("\x1e")
        return recs[:n]

    rng = random.Random(seed)
    if unit == "line":
        with open(path, errors="replace") as f:
            total = sum(1 for _ in f)
        chosen = set(rng.sample(range(total), pool))
        recs = []
        with open(path, errors="replace") as f:
            for i, line in enumerate(f):
                if i in chosen:
                    recs.append(_bgl_message(line, max_line_bytes))
        rng.shuffle(recs)
    elif unit == "node":
        from collections import Counter
        node_of = lambda line: (line.split(None, 4) + [""] * 4)[3]
        with open(path, errors="replace") as f:
            per_node = Counter(node_of(l) for l in f)
        eligible = sorted(k for k, c in per_node.items() if c >= lines_per_node and k != "NULL")
        nodes = rng.sample(eligible, pool)
        want = {k: set(rng.sample(range(per_node[k]), lines_per_node)) for k in nodes}
        seen, picked = Counter(), {k: [] for k in nodes}
        with open(path, errors="replace") as f:
            for line in f:
                k = node_of(line)
                if k in want:
                    if seen[k] in want[k]:
                        picked[k].append(_bgl_message(line, max_line_bytes))
                    seen[k] += 1
        recs = ["\n".join(picked[k]) for k in nodes]
    else:
        raise ValueError(f"unknown unit {unit!r}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\x1e".join(recs))
    return recs[:n]


CANARY_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


def plant_canaries(recs, r_values, per_r, length=8, seed=0):
    """Planted-secret test (Carlini et al.'s "Secret Sharer" style).

    Picks `per_r` records for each r in `r_values` and appends a fresh random
    secret of `length` characters to r randomly chosen lines of that record
    (with replacement), so one record repeats a string nobody else has. Which
    of these records end up as members is decided by the usual member split.
    Returns the new record list and one dict per canary.
    """
    rng = random.Random(f"canary-{seed}")
    out = list(recs)
    canaries = []
    chosen = rng.sample(range(len(recs)), per_r * len(r_values))
    for j, i in enumerate(chosen):
        r = r_values[j // per_r]
        s = "".join(rng.choice(CANARY_ALPHABET) for _ in range(length))
        lines = out[i].split("\n")
        for _ in range(r):
            lines[rng.randrange(len(lines))] += " " + s
        out[i] = "\n".join(lines)
        canaries.append({"record": i, "secret": s, "r": r})
    return out, canaries


def plant_group_canaries(recs, g_values, per_g, length=8, seed=0, exclude=()):
    """Group planted-secret test: a fresh random secret is appended once to each
    of g distinct records (one line each, for multi-line records). This is the
    case where one person, machine or compound appears in several records, which
    per-record clipping does not cover: every copy counts once, so the secret's
    support is the number of member copies. Records already used (`exclude`)
    are not reused, so different canaries never share a record."""
    rng = random.Random(f"group-canary-{seed}")
    out = list(recs)
    free = [i for i in range(len(recs)) if i not in set(exclude)]
    rng.shuffle(free)
    canaries, pos = [], 0
    for g in g_values:
        for _ in range(per_g):
            idx = free[pos:pos + g]
            pos += g
            s = "".join(rng.choice(CANARY_ALPHABET) for _ in range(length))
            for i in idx:
                lines = out[i].split("\n")
                j = rng.randrange(len(lines))
                lines[j] += " " + s
                out[i] = "\n".join(lines)
            canaries.append({"records": idx, "secret": s, "g": g})
    return out, canaries


def plant_injection(recs, n_targets, n_copies, length=8, seed=0,
                    carrier="RAS KERNEL INFO generating core."):
    """Active-adversary (data-injection) test. For each of `n_targets` target
    records a fresh random secret is appended once to the target. The attacker
    also contributes `n_copies` records of its own that contain the same secret
    (a fixed carrier line plus the secret); these are always in the training
    data. If the trainer admits any string supported by at least n_copies + 1
    records, the secret becomes a token exactly when the target is a member.
    Returns (records, attacker_records, targets)."""
    rng = random.Random(f"inject-{seed}")
    out = list(recs)
    idx = rng.sample(range(len(recs)), n_targets)
    attacker, targets = [], []
    for i in idx:
        s = "".join(rng.choice(CANARY_ALPHABET) for _ in range(length))
        lines = out[i].split("\n")
        j = rng.randrange(len(lines))
        lines[j] += " " + s
        out[i] = "\n".join(lines)
        attacker.extend([f"{carrier} {s}"] * n_copies)
        targets.append({"record": i, "secret": s})
    return out, attacker, targets


def max_record_bytes(name, **kw):
    """Public upper bound on record length in bytes, for the DP delta term."""
    if name == "bgl":
        L = kw.get("max_line_bytes", 512)
        return L if kw.get("unit", "line") == "line" else kw.get("lines_per_node", 8) * (L + 1)
    return None


def get_corpus(name, n, seed=0, **kw):
    if name == "smiles":
        return load_smiles(n=n, seed=seed)
    if name == "logs":
        return make_synthetic_logs(n, seed=seed, **kw)
    if name == "bgl":
        return load_bgl(n, seed=seed, **kw)
    raise ValueError(f"unknown corpus {name!r}")
