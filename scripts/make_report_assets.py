#!/usr/bin/env python
"""Figures and the numbers table for the final report and slides.

Reads results/*.json, pools the original seed-0 runs with the seed suite
(scripts/seed_suite.sh) and the one-run audit suite (scripts/audit_suite.sh),
and writes
    report/figures/*.pdf (+ .png)   the figures
    report/numbers.md               every number quoted in the report, with spread

Palette: the validated categorical slots used by scripts/make_figures.py
(blue / orange / aqua). Aqua is under 3:1 contrast on the light surface, so
every series is also direct-labelled and has its own marker shape.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dpbpe import accountant  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "report" / "figures"; OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#ffffff"; INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#8a8982"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#c9c8c3", "grid.color": "#ebeae5", "grid.linewidth": 0.7,
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "lines.markersize": 5.5, "pdf.fonttype": 42,
})
SEEDS = [0, 1, 2, 3, 4]
CORPORA = [("smiles", "SMILES (molecule)", BLUE, "o"),
           ("bgl-line", "BGL (log line)", ORANGE, "s"),
           ("bgl-node", "BGL (machine)", AQUA, "^")]


def load(tag):
    p = RES / f"{tag}.json"
    return json.load(open(p)) if p.exists() else None


def tag_for(kind, corpus, seed, **k):
    """Result tag of one configuration at one seed (seed 0 = the original runs)."""
    if kind == "vcurve":
        if seed:
            return f"seed{seed}-{corpus}-vcurve-V{k['V']}"
        if corpus == "smiles":
            return {4096: "dec-smiles-G1-V4096", 8192: "dec-smiles-G1-V8192"}.get(
                k["V"], f"vcurve-V{k['V']}")
        return f"{corpus}-vcurve-V{k['V']}"
    if kind in ("lap", "lapbig"):
        V = 8192 if kind == "lap" else 32768
        base = f"{kind}-V{V}-b{k['b']}"
        if seed:
            return f"seed{seed}-{corpus}-{base}"
        return base if corpus == "smiles" else f"{corpus}-{base}"
    if kind == "clip":
        return (f"seed{seed}-" if seed else "") + f"bgl-node-clip-V{k['V']}-C1"
    if kind == "canary":
        return (f"seed{seed}-" if seed else "") + f"bgl-node-canary-V{k['V']}-C{k['C']}"
    if kind == "dp":
        return (f"seed{seed}-" if seed else "") + f"{corpus}-dp-V1024-eps8-noisytau"
    raise ValueError(kind)


def runs(kind, corpus, **k):
    return [d for d in (load(tag_for(kind, corpus, s, **k)) for s in SEEDS) if d]


def tpr(d): return 100 * d["attack_frequency_estimation"]["tpr_at_1pct_fpr"]
def auc(d): return d["attack_frequency_estimation"]["auc"]
def bpt(d): return d["utility"]["bytes_per_token"]


def stat(ds, f):
    v = np.array([f(d) for d in ds], dtype=float)
    if not len(v):
        return None
    return {"mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else 0.0,
            "min": v.min(), "max": v.max(), "n": len(v)}


def fmt(s, nd=1, unit=""):
    if s is None:
        return "n/a"
    if s["n"] == 1:
        return f"{s['mean']:.{nd}f}{unit} (1 seed)"
    return f"{s['mean']:.{nd}f} ± {s['sd']:.{nd}f}{unit} [{s['min']:.{nd}f}, {s['max']:.{nd}f}] (n={s['n']})"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------ Fig: V-curve
def fig_vcurve(md):
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    md.append("\n## Vocabulary-size curve, plain BPE (TPR@1%FPR %, AUC, bytes/token)\n")
    for corpus, label, c, mk in CORPORA:
        Vs = [4096, 8192, 16384, 32768] if corpus != "bgl-node" else [4096, 8192, 16384]
        xs, mean, lo, hi = [], [], [], []
        for V in Vs:
            ds = runs("vcurve", corpus, V=V)
            s = stat(ds, tpr)
            if not s:
                continue
            xs.append(V); mean.append(s["mean"]); lo.append(s["min"]); hi.append(s["max"])
            md.append(f"- {label}, V={V}: TPR {fmt(s, 1, '%')}; AUC {fmt(stat(ds, auc), 3)}; "
                      f"b/t {fmt(stat(ds, bpt), 2)}")
        ax.fill_between(xs, lo, hi, color=c, alpha=0.16, lw=0)
        ax.plot(xs, mean, color=c, marker=mk, label=label, markeredgecolor=SURFACE,
                markeredgewidth=1.0, zorder=3)
    ax.axhline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.annotate("chance (1%)", xy=(37000, 1), xytext=(-2, 3), textcoords="offset points",
                color=INK2, fontsize=7.5, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4096, 8192, 16384, 32768]); ax.set_xticklabels(["4,096", "8,192", "16,384", "32,768"])
    ax.set_xlim(3600, 37000); ax.set_ylim(0, 102)
    ax.set_xlabel("Vocabulary size $V$"); ax.set_ylabel("Members caught at 1% FPR (%)")
    ax.grid(True, axis="y"); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "vcurve")


# ------------------------------------------------- Fig: Laplace noise sweep
def fig_laplace(md):
    bs = ["0.25", "0.5", "1", "2", "5", "10", "25"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharex=True)
    md.append("\n## Laplace on every merge, V=8192 (noise sweep is seed 0; ends have seeds)\n")
    for corpus, label, c, mk in CORPORA[:2]:
        d0 = [load(tag_for("lap", corpus, 0, b=b)) for b in bs]
        x = [float(b) for b, d in zip(bs, d0) if d]
        d0 = [d for d in d0 if d]
        for ax, f in zip(axes, (tpr, bpt)):
            ax.plot(x, [f(d) for d in d0], color=c, marker=mk, label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)
        for b in ("0.25", "25"):
            ds = runs("lap", corpus, b=b)
            for ax, f in zip(axes, (tpr, bpt)):
                s = stat(ds, f)
                if s and s["n"] > 1:
                    ax.vlines(float(b), s["min"], s["max"], color=c, lw=3.2, alpha=0.3, zorder=2)
            md.append(f"- {label}, b={b}: TPR {fmt(stat(ds, tpr), 1, '%')}; "
                      f"AUC {fmt(stat(ds, auc), 3)}; b/t {fmt(stat(ds, bpt), 2)}")
        v = runs("vcurve", corpus, V=8192)
        md.append(f"- {label}, no noise (plain, C=0): TPR {fmt(stat(v, tpr), 1, '%')}; b/t {fmt(stat(v, bpt), 2)}")
    axes[0].set_ylabel("Members caught at 1% FPR (%)"); axes[0].set_title("Privacy gets worse")
    axes[1].set_ylabel("Bytes per token (held-out)"); axes[1].set_title("Utility gets worse")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Laplace noise scale $b$")
        ax.set_xticks([0.25, 1, 5, 25]); ax.set_xticklabels(["0.25", "1", "5", "25"])
        ax.grid(True, axis="y"); ax.set_axisbelow(True); ax.set_ylim(bottom=0)
    axes[1].legend(loc="lower left", frameon=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "laplace")


# ------------------------------------------------------- Fig: epsilon audit
def audit_runs(corpus, b):
    return [d for d in (load(f"audit1run-{corpus}-lapbig-V32768-b{b}-seed{s}") for s in SEEDS) if d]


def fig_audit(md):
    T = 32768 - 256
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    grid = np.geomspace(3, 3000, 200)
    claim = [accountant.total_epsilon(T, 1 / b)["best"] for b in grid]
    ax.plot(grid, claim, color=INK, lw=1.8, zorder=3)
    ax.annotate("claimed $\\varepsilon$ (naive accountant)", xy=(40, accountant.total_epsilon(T, 1 / 40)["best"]),
                xytext=(7, 5), textcoords="offset points", color=INK, fontsize=8)
    md.append("\n## One-run audit (Steinke et al. 2023), Laplace on every merge, V=32768\n")
    any_pts = False
    for corpus, label, c, mk in CORPORA[:2]:
        xs, mean, lo, hi = [], [], [], []
        for b in ("5", "25", "100", "500", "2000"):
            ds = audit_runs(corpus, b)
            if not ds:
                continue
            s = stat(ds, lambda d: d["audit"]["one_run"]["eps_lower_bound"])
            cl = accountant.total_epsilon(T, 1 / float(b))["best"]
            xs.append(float(b)); mean.append(s["mean"]); lo.append(s["min"]); hi.append(s["max"])
            md.append(f"- {label}, b={b}: claimed eps {cl:.2f}; one-run lower bound {fmt(s, 2)}; "
                      f"TPR {fmt(stat(ds, tpr), 1, '%')}; AUC {fmt(stat(ds, auc), 3)}; b/t {fmt(stat(ds, bpt), 2)}; "
                      f"guesses/correct (first seed) {ds[0]['audit']['one_run']['n_guesses']}/{ds[0]['audit']['one_run']['n_correct']}")
        if xs:
            any_pts = True
            # nudge the two corpora apart so equal bounds do not hide each other
            xs = [x * (0.9 if corpus == "smiles" else 1.11) for x in xs]
            ax.vlines(xs, lo, hi, color=c, lw=3.2, alpha=0.3, zorder=2)
            ax.plot(xs, mean, color=c, marker=mk, ls="none", label=f"audited lower bound, {label}",
                    markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=4, markersize=6.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(3, 3000); ax.set_ylim(0.2, 1500)
    ax.set_yticks([0.5, 1, 2, 4, 8, 32, 128, 512]); ax.set_yticklabels(["0.5", "1", "2", "4", "8", "32", "128", "512"])
    ax.set_xticks([5, 25, 100, 500, 2000]); ax.set_xticklabels(["5", "25", "100", "500", "2,000"])
    ax.set_xlabel("Laplace noise scale $b$"); ax.set_ylabel("$\\varepsilon$")
    ax.grid(True, which="major"); ax.set_axisbelow(True)
    if any_pts:
        ax.legend(loc="lower left", frameon=False)
    save(fig, "audit")

    md.append("\n## One-run audit of the noisy-threshold mechanism, V_max=1024 (should not be refuted)\n")
    for corpus in ("bgl-line", "bgl-node"):
        for e in (1, 2, 4, 8):
            ds = dp_audit_runs(corpus, e)
            if ds:
                md.append(f"- {corpus}, eps={e}: one-run lower bound {fmt(stat(ds, lambda d: d['audit']['one_run']['eps_lower_bound']), 2)}; "
                          f"TPR {fmt(stat(ds, tpr), 1, '%')}; AUC {fmt(stat(ds, auc), 3)}; "
                          f"merges {fmt(stat(ds, lambda d: d['merges_realised']), 0)}; b/t {fmt(stat(ds, bpt), 2)}")


def dp_audit_runs(corpus, e):
    return [d for d in (load(f"audit1run-{corpus}-dp-V1024-eps{e}-noisytau-seed{s}") for s in SEEDS) if d]


# ----------------------------------------------- Fig: privacy-utility plane
def fig_plane(md):
    import glob
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    spec = [("SMILES (molecule)", ["ctrl-vanilla-V*", "dec-smiles-G1-V*", "vcurve-V*"],
             "thr-V32768-b*-tau*", "lap-V8192-b*", None, "vexp2-cap1-eps*"),
            ("BGL (log line)", ["bgl-line-ctrl-V*", "bgl-line-vcurve-V*"],
             "bgl-line-thr-V32768-b*-tau*", "bgl-line-lap-V8192-b*", "bgl-line-dp-V*-noisytau", None)]
    def pts(pat):
        out = []
        for p in sorted(glob.glob(str(RES / f"{pat}.json"))):
            d = json.load(open(p))
            if d.get("attack_frequency_estimation"):
                out.append((bpt(d), max(tpr(d), 0.3), d["utility"]["vocab_size"]))
        return out
    for ax, (title, plain, thr, lap, dp, vexp) in zip(axes, spec):
        base = sorted({p for pat in plain for p in pts(pat)})
        ax.plot([p[0] for p in base], [p[1] for p in base], color=INK2, lw=1.4, marker=".",
                markersize=4, label="plain BPE, $V$ swept", zorder=2)
        t = pts(thr)
        ax.plot([p[0] for p in t], [p[1] for p in t], ls="none", marker="o", color=BLUE,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label="Laplace + threshold", zorder=3)
        lp = pts(lap)
        ax.plot([p[0] for p in lp], [p[1] for p in lp], ls="none", marker="s", color=ORANGE,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label="Laplace on every merge", zorder=3)
        if dp:
            q = pts(dp)
            ax.plot([p[0] for p in q], [p[1] for p in q], ls="none", marker="^", color=AQUA,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, markersize=6.5,
                    label="noisy threshold, $\\varepsilon\\leq 8$ (proved)", zorder=4)
        if vexp:
            q = pts(vexp)
            ax.plot([p[0] for p in q], [p[1] for p in q], ls="none", marker="D", color=AQUA,
                    markeredgecolor=SURFACE, markeredgewidth=0.8,
                    label="public base + private tail", zorder=4)
        ax.axhline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.set_yscale("log"); ax.set_ylim(0.5, 130)
        ax.set_yticks([1, 3, 10, 30, 100]); ax.set_yticklabels(["1", "3", "10", "30", "100"])
        ax.set_xlabel("Bytes per token (higher = better)"); ax.set_title(title)
        ax.grid(True, which="major"); ax.set_axisbelow(True)
    axes[0].set_ylabel("Members caught at 1% FPR (%)")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.tight_layout(w_pad=1.2)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.02), fontsize=7.8, handletextpad=0.4, columnspacing=1.4)
    save(fig, "plane")


# ---------------------------------------------------- Fig: planted secrets
def fig_canary(md):
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    md.append("\n## Planted-secret test, BGL machines (fraction of member secrets learned, pooled over seeds)\n")
    series = [(16384, 0, "plain BPE, $V$=16,384", BLUE, "o"),
              (4096, 0, "plain BPE, $V$=4,096", ORANGE, "s"),
              (16384, 1, "clipped $C$=1, $V$=16,384", AQUA, "^"),
              (4096, 1, "clipped $C$=1, $V$=4,096", AQUA, "v")]
    for V, C, label, c, mk in series:
        ds = runs("canary", "bgl-node", V=V, C=C)
        if not ds:
            continue
        rs = sorted(int(r) for r in ds[0]["canaries"]["per_r"])
        frac, tot = [], []
        for r in rs:
            n = sum(d["canaries"]["per_r"][str(r)]["n_members"] for d in ds)
            k = sum(round(d["canaries"]["per_r"][str(r)]["tpr"] * d["canaries"]["per_r"][str(r)]["n_members"]) for d in ds)
            frac.append(100 * k / n); tot.append(n)
        ax.plot(rs, frac, color=c, marker=mk, label=label, markeredgecolor=SURFACE,
                markeredgewidth=1.0, zorder=3, ls="-" if C == 0 else (0, (3, 2)))
        fr = [d["merge_frontier_median"] for d in ds]
        md.append(f"- V={V}, C={C} ({len(ds)} seeds; last-merge count median {np.mean(fr):.1f}; "
                  f"TPR {fmt(stat(ds, tpr), 1, '%')}; b/t {fmt(stat(ds, bpt), 2)}): "
                  + ", ".join(f"r={r}: {f:.0f}% of {n}" for r, f, n in zip(rs, frac, tot)))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256]); ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax.set_ylim(-3, 104)
    ax.set_xlabel("Times the secret is repeated inside its one record ($r$)")
    ax.set_ylabel("Planted secrets learned (%)")
    ax.grid(True, axis="y"); ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.08))
    save(fig, "canary")


def table_misc(md):
    md.append("\n## Clipping at machine level, no planted secrets (C=1 vs plain)\n")
    for V in (4096, 16384):
        p, c = runs("vcurve", "bgl-node", V=V), runs("clip", "bgl-node", V=V)
        md.append(f"- V={V}: plain TPR {fmt(stat(p, tpr), 1, '%')}, AUC {fmt(stat(p, auc), 3)}, b/t {fmt(stat(p, bpt), 2)} | "
                  f"C=1 TPR {fmt(stat(c, tpr), 1, '%')}, AUC {fmt(stat(c, auc), 3)}, b/t {fmt(stat(c, bpt), 2)}")
    md.append("\n## Laplace on every merge at V=32768, b=500, exact-half split (naive claim eps=2.03)\n")
    for corpus, label, *_ in CORPORA[:2]:
        ds = runs("lapbig", corpus, b="500")
        md.append(f"- {label}: TPR {fmt(stat(ds, tpr), 1, '%')}; AUC {fmt(stat(ds, auc), 3)}; b/t {fmt(stat(ds, bpt), 2)}")
    md.append("\n## Noisy-threshold mechanism, eps=8, delta=1e-6, V_max=1024 (exact-half split)\n")
    for corpus in ("bgl-line", "bgl-node"):
        ds = runs("dp", corpus)
        md.append(f"- {corpus}: TPR {fmt(stat(ds, tpr), 1, '%')}; AUC {fmt(stat(ds, auc), 3)}; "
                  f"realised V {fmt(stat(ds, lambda d: d['utility']['vocab_size']), 0)}; b/t {fmt(stat(ds, bpt), 2)}")


# ------------------------------------------------------------ LaTeX tables
TAB = ROOT / "report" / "tables"


def pm(s, nd=1):
    """mean +- sd for LaTeX; plain value when there is a single seed."""
    if s is None:
        return "--"
    if s["n"] == 1:
        return f"{s['mean']:.{nd}f}"
    return f"{s['mean']:.{nd}f} $\\pm$ {s['sd']:.{nd}f}"


def write_table(name, colspec, header, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    while rows and not rows[-1]:
        rows = rows[:-1]
    rows = [r for i, r in enumerate(rows) if r or (i > 0 and rows[i - 1])]
    body = "\n".join(" & ".join(r) + r" \\" if r else r"\midrule" for r in rows)
    (TAB / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")
    print("wrote table", name)


def tables():
    T = 32768 - 256
    # -- audit: claimed vs audited epsilon
    rows = []
    for corpus, label, *_ in CORPORA[:2]:
        for b in ("5", "25", "100", "500", "2000"):
            ds = audit_runs(corpus, b)
            if not ds:
                continue
            lb = stat(ds, lambda d: d["audit"]["one_run"]["eps_lower_bound"])
            cl = accountant.total_epsilon(T, 1 / float(b))["best"]
            verdict = "refuted" if lb["max"] > cl and lb["min"] > cl else "--"
            short = {"smiles": "SMILES", "bgl-line": "BGL line"}[corpus]
            rows.append([short, f"{int(b):,}", f"{cl:.2f}", f"{lb['mean']:.2f} [{lb['min']:.2f}, {lb['max']:.2f}]",
                         pm(stat(ds, tpr)), pm(stat(ds, bpt), 2), str(lb["n"]), verdict])
        rows.append([])
    write_table("audit", "llrrrrcl",
                r"Corpus & $b$ & Claimed $\varepsilon$ & Audited $\varepsilon \geq$ [min, max] & TPR (\%) & B/tok & Seeds & Verdict",
                rows[:-1])

    # -- one-run audit of the proved mechanism
    rows = []
    for corpus, label in (("bgl-line", "Log line"), ("bgl-node", "Machine")):
        for e in (1, 2, 4, 8):
            ds = dp_audit_runs(corpus, e)
            if not ds:
                continue
            lb = stat(ds, lambda d: d["audit"]["one_run"]["eps_lower_bound"])
            rows.append([label, str(e), f"{lb['max']:.2f}", pm(stat(ds, lambda d: d["merges_realised"]), 0),
                         pm(stat(ds, tpr)), pm(stat(ds, auc), 3), pm(stat(ds, bpt), 2), str(len(ds))])
        rows.append([])
    write_table("dpaudit", "lrrrrrrc",
                r"Record & Claimed $\varepsilon$ & Audited $\varepsilon \geq$ (max over seeds) & Merges & TPR (\%) & AUC & B/tok & Seeds",
                rows[:-1])

    # -- vocabulary-size curve
    rows = []
    for corpus, label, *_ in CORPORA:
        for V in (4096, 8192, 16384, 32768):
            ds = runs("vcurve", corpus, V=V)
            if not ds:
                continue
            tail = [np.median(d["merge_frontier_counts_tail"]) for d in ds if d.get("merge_frontier_counts_tail")]
            rows.append([label, f"{V:,}", f"{np.mean(tail):.0f}" if tail else "--", pm(stat(ds, tpr)),
                         pm(stat(ds, auc), 3), pm(stat(ds, bpt), 2), str(len(ds))])
        rows.append([])
    write_table("vcurve", "lrrrrrc",
                r"Corpus (record) & $V$ & Last-merge count & TPR@1\% (\%) & AUC & Bytes/token & Seeds", rows[:-1])

    # -- the proved mechanism against plain BPE of the same realised size
    rows = []
    for unit, label in (("line", "Log line"), ("node", "Machine")):
        for V in (1024, 4096):
            for e in (1, 2, 4, 8):
                d = load(f"bgl-{unit}-dp-V{V}-eps{e}-noisytau")
                if not d:
                    continue
                v = d["utility"]["vocab_size"]
                c = load(f"bgl-{unit}-ctrl-V{v}")
                rows.append([label, f"{V:,}", str(e), f"{d['config']['noise_b']:.0f}", f"{d['config']['tau']:,.0f}",
                             str(d["merges_realised"]), f"{tpr(d):.1f}", f"{bpt(d):.2f}",
                             f"{tpr(c):.1f}" if c else "--", f"{bpt(c):.2f}" if c else "1.00"])
        rows.append([])
    write_table("dp", "lrrrrrrrrr",
                r"& & & & & & \multicolumn{2}{c}{Noisy threshold} & \multicolumn{2}{c}{Plain BPE, same $V$} \\ \cmidrule(lr){7-8}\cmidrule(lr){9-10}" "\n"
                r"Record & $V_{\max}$ & $\varepsilon$ & $b$ & $\tau$ & Merges & TPR & B/tok & TPR & B/tok",
                rows[:-1])

    # -- Laplace + fixed threshold against plain BPE of the same realised size
    rows = []
    for label, pre, ctrl in (("SMILES", "thr-V32768-b1-tau", "ctrl-vanilla-V"),
                             ("BGL line", "bgl-line-thr-V32768-b1-tau", "bgl-line-ctrl-V")):
        for tau in (10, 15, 25, 50, 100, 200):
            d = load(f"{pre}{tau}")
            if not d:
                continue
            v = d["utility"]["vocab_size"]; c = load(f"{ctrl}{v}")
            rows.append([label, str(tau), f"{v:,}", f"{tpr(d):.2f}", f"{bpt(d):.2f}",
                         f"{tpr(c):.2f}" if c else "--", f"{bpt(c):.2f}" if c else "--"])
        rows.append([])
    write_table("thr", "lrrrrrr",
                r"& & & \multicolumn{2}{c}{Laplace + threshold} & \multicolumn{2}{c}{Plain BPE, same $V$} \\ \cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
                r"Corpus & $\tau$ & Realised $V$ & TPR & B/tok & TPR & B/tok", rows[:-1])

    # -- clipping at machine level
    rows = []
    for V in (4096, 16384):
        for label, ds in (("plain BPE", runs("vcurve", "bgl-node", V=V)),
                          ("clipped, $C=1$", runs("clip", "bgl-node", V=V)),
                          ("clipped, $C=4$", [d for d in [load(f"bgl-node-clip-V{V}-C4")] if d]),
                          ("plain, machine ID kept once", [d for d in [load(f"bgl-node-idonce-V{V}-C0")] if d])):
            if ds:
                rows.append([f"{V:,}", label, pm(stat(ds, tpr)), pm(stat(ds, auc), 3), pm(stat(ds, bpt), 2), str(len(ds))])
        rows.append([])
    write_table("clip", "rlrrrc", r"$V$ & Training & TPR@1\% (\%) & AUC & Bytes/token & Seeds", rows[:-1])


# ------------------------------------------------ Fig: leakage vs last-merge count
def last_count(d):
    t = d.get("merge_frontier_counts_tail") or []
    return float(np.median(t)) if t else None


def fig_support(md):
    import glob
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    groups = {"smiles": [], "bgl-line": [], "node-raw": [], "node-clip": []}
    for p in glob.glob(str(RES / "*.json")):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        c = d.get("config", {}); a = d.get("attack_frequency_estimation")
        if not a or c.get("mechanism") != "vanilla" or c.get("group_size", 1) != 1:
            continue
        if c.get("canary_r") or c.get("node_id") == "once" or c.get("corpus") == "logs":
            continue
        if c.get("n_records", 0) < 4000 or last_count(d) is None:
            continue
        clipped = c.get("clip_C") not in (0, None)
        if c["corpus"] == "smiles" and not clipped:
            key = "smiles"
        elif c["corpus"] == "bgl" and c.get("record_unit") == "line" and not clipped:
            key = "bgl-line"
        elif c["corpus"] == "bgl" and c.get("record_unit") == "node":
            if clipped and c.get("clip_C") != 1:
                continue
            key = "node-clip" if clipped else "node-raw"
        else:
            continue
        groups[key].append((last_count(d), max(tpr(d), 0.5)))
    style = [("smiles", "SMILES (molecule)", BLUE, "o", True),
             ("bgl-line", "BGL (log line)", ORANGE, "s", True),
             ("node-raw", "BGL (machine), raw counts", AQUA, "^", False),
             ("node-clip", "BGL (machine), clipped $C$=1", AQUA, "^", True)]
    md.append("\n## Leakage against the count of the last merges, all plain-BPE runs (median TPR@1%FPR % by count bin)\n")
    for key, label, c, mk, filled in style:
        pts = groups[key]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker=mk, markersize=5.5,
                markerfacecolor=c if filled else SURFACE, markeredgecolor=SURFACE if filled else c,
                markeredgewidth=0.8 if filled else 1.4, color=c, label=label, alpha=0.9, zorder=3)
        bins = [(1, 1), (2, 2), (3, 6), (7, 15), (16, 1e9)]
        md.append(f"- {label} ({len(pts)} runs): " + "; ".join(
            f"count {lo:g}{'' if lo == hi else ('-' + (f'{hi:g}' if hi < 1e9 else 'up'))}: "
            f"{np.median([t for f, t in pts if lo <= f <= hi]):.1f}% (n={sum(lo <= f <= hi for f, _ in pts)})"
            for lo, hi in bins if any(lo <= f <= hi for f, _ in pts)))
    for e in (8, 1):
        k = accountant.min_support_floor(e, 1e-6)
        ax.axvline(k, color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=1)
        ax.annotate(f"DP floor, $\\varepsilon$={e}", xy=(k, 118), xytext=(3, 0), textcoords="offset points",
                    fontsize=7.2, color=INK2, va="top", rotation=90)
    ax.axhline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.8, 4e4); ax.set_ylim(0.4, 130)
    ax.set_yticks([1, 3, 10, 30, 100]); ax.set_yticklabels(["1", "3", "10", "30", "100"])
    ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("Count of the last merges"); ax.set_ylabel("Members caught at 1% FPR (%)")
    ax.grid(True, which="major"); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False)
    save(fig, "support")


# ----------------------------------------------------- Fig: corpus-size sweep
def fig_nsweep(md):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    series = [("smiles", 8192, "SMILES, $V$=8,192", BLUE, "o", "-"),
              ("smiles", 16384, "SMILES, $V$=16,384", BLUE, "o", (0, (3, 2))),
              ("bgl-line", 16384, "BGL lines, $V$=16,384", ORANGE, "s", "-"),
              ("bgl-line", 32768, "BGL lines, $V$=32,768", ORANGE, "s", (0, (3, 2)))]
    md.append("\n## Corpus-size sweep, plain BPE at fixed V (seed 0)\n")
    for corpus, V, label, c, mk, ls in series:
        pts = []
        for N in (5000, 10000, 20000, 40000, 80000, 160000):
            d = load(f"nsweep-{corpus}-N{N}-V{V}-seed0")
            if d:
                pts.append((N // 2, last_count(d), tpr(d), auc(d), bpt(d)))
        if not pts:
            continue
        x = [p[0] for p in pts]
        axes[0].plot(x, [p[1] for p in pts], color=c, marker=mk, ls=ls, label=label,
                     markeredgecolor=SURFACE, markeredgewidth=0.9, zorder=3)
        axes[1].plot(x, [max(p[2], 0.5) for p in pts], color=c, marker=mk, ls=ls, label=label,
                     markeredgecolor=SURFACE, markeredgewidth=0.9, zorder=3)
        md.append(f"- {label}: " + "; ".join(
            f"n={p[0]}: count {p[1]:g}, TPR {p[2]:.1f}%, AUC {p[3]:.3f}, b/t {p[4]:.2f}" for p in pts))
    axes[0].set_yscale("log"); axes[0].set_yticks([1, 2, 4, 8, 16]); axes[0].set_yticklabels(["1", "2", "4", "8", "16"])
    axes[0].set_ylabel("Count of the last merges"); axes[0].set_title("Support grows with the corpus")
    axes[1].set_yscale("log"); axes[1].set_yticks([1, 3, 10, 30, 100]); axes[1].set_yticklabels(["1", "3", "10", "30", "100"])
    axes[1].axhline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    axes[1].set_ylabel("Members caught at 1% FPR (%)"); axes[1].set_title("and the leak closes")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([2500, 10000, 40000]); ax.set_xticklabels(["2,500", "10,000", "40,000"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Training records"); ax.grid(True, which="major"); ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.2, bbox_to_anchor=(0.0, 0.98))
    fig.tight_layout(w_pad=1.8)
    save(fig, "nsweep")


# ------------------------------------------- Fig + table: batched vs per-merge
BSEEDS = [1, 2, 3]
BCORP = [("bgl-line", "BGL (log line)", "Log line"), ("bgl-node", "BGL (machine)", "Machine"),
         ("smiles", "SMILES (molecule)", "Molecule")]


def batched_runs(corpus, e, ctrl=False):
    pre = "batchedctrl" if ctrl else "batched"
    return [d for d in (load(f"{pre}-{corpus}-eps{e}-seed{s}") for s in BSEEDS) if d]


def permerge_runs(corpus, e):
    return [d for d in (load(f"audit1run-{corpus}-dp-V1024-eps{e}-noisytau-seed{s}") for s in BSEEDS) if d]


def fig_batched(md):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), sharey=True)
    eps = [1, 2, 4, 8]
    md.append("\n## Batched mechanism (R=6, V_max=8192; seeds 1-3) vs per-merge noisy threshold (V_max=1024) vs plain BPE at the same realised V\n")
    rows = []
    for ax, (corpus, title, short) in zip(axes, BCORP):
        def line(getter, f, color, mk, label, ls="-"):
            xs, m, lo, hi = [], [], [], []
            for e in eps:
                st = stat(getter(e), f)
                if st:
                    xs.append(e); m.append(st["mean"]); lo.append(st["min"]); hi.append(st["max"])
            if xs:
                ax.vlines(xs, lo, hi, color=color, lw=3.0, alpha=0.3, zorder=2)
                ax.plot(xs, m, color=color, marker=mk, ls=ls, label=label, markeredgecolor=SURFACE,
                        markeredgewidth=0.9, zorder=3)
        line(lambda e: batched_runs(corpus, e, ctrl=True), bpt, INK2, ".", "plain BPE, same $V$ (no guarantee)", (0, (3, 2)))
        line(lambda e: batched_runs(corpus, e), bpt, BLUE, "o", "batched rounds (proved)")
        if corpus != "smiles":
            line(lambda e: permerge_runs(corpus, e), bpt, ORANGE, "s", "per-merge noisy threshold (proved)")
        ax.set_xscale("log", base=2); ax.set_xticks(eps); ax.set_xticklabels([str(e) for e in eps])
        ax.set_xlabel("$\\varepsilon$  ($\\delta=10^{-6}$)"); ax.set_title(title)
        ax.grid(True, axis="y"); ax.set_axisbelow(True); ax.set_ylim(0, None)
        for e in eps:
            b, c, pm_ = batched_runs(corpus, e), batched_runs(corpus, e, ctrl=True), permerge_runs(corpus, e)
            if not b:
                continue
            lb = stat(b, lambda d: d["audit"]["one_run"]["eps_lower_bound"])
            md.append(f"- {title}, eps={e}: batched merges {fmt(stat(b, lambda d: d['merges_realised']), 0)}, "
                      f"V {fmt(stat(b, lambda d: d['utility']['vocab_size']), 0)}, b/t {fmt(stat(b, bpt), 2)}, "
                      f"TPR {fmt(stat(b, tpr), 1, '%')}, AUC {fmt(stat(b, auc), 3)}, audit max {lb['max']:.2f}, "
                      f"sigma {b[0]['config']['sigma']:.1f}, tau {b[0]['config']['tau']:.0f} | "
                      f"per-merge b/t {fmt(stat(pm_, bpt), 2)}, merges {fmt(stat(pm_, lambda d: d['merges_realised']), 0)} | "
                      f"plain same V b/t {fmt(stat(c, bpt), 2)}, TPR {fmt(stat(c, tpr), 1, '%')}")
            rows.append([short, str(e), f"{b[0]['config']['tau']:,.0f}",
                         pm(stat(b, lambda d: d["merges_realised"]), 0), pm(stat(b, bpt), 2), pm(stat(b, tpr)),
                         f"{lb['max']:.2f}",
                         pm(stat(pm_, lambda d: d["merges_realised"]), 0) if pm_ else "--",
                         pm(stat(pm_, bpt), 2) if pm_ else "--",
                         pm(stat(c, bpt), 2) if c else "--", pm(stat(c, tpr)) if c else "--"])
        rows.append([])
    axes[0].set_ylabel("Bytes per token (held-out)")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.03), fontsize=7.8, handletextpad=0.4, columnspacing=1.4)
    save(fig, "batched")
    write_table("batched", "lrrrrrrrrrr",
                r"& & \multicolumn{5}{c}{Batched rounds} & \multicolumn{2}{c}{Per-merge} & \multicolumn{2}{c}{Plain, same $V$} \\ \cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}" "\n"
                r"Record & $\varepsilon$ & $\tau$ & Merges & B/tok & TPR & Audit & Merges & B/tok & B/tok & TPR",
                rows[:-1])


def table_floor():
    """What support each route to (eps, 1e-6)-DP demands, on BGL log lines."""
    rows = []
    for e in (1, 2, 4, 8):
        fl = accountant.min_support_floor(e, 1e-6)
        bt = accountant.batched_params_for_target(e, 1e-6, 6, 64)
        pmr = accountant.threshold_params_for_target(e, 1e-6, 768, 1, 511, True)
        rows.append([str(e), str(fl), f"{bt['sigma']:.0f}", f"{bt['tau']:,.0f}", f"{pmr['b']:.0f}", f"{pmr['tau']:,.0f}",
                     f"{pmr['tau'] / bt['tau']:.1f}$\\times$"])
    write_table("floor", "rrrrrrr",
                r"& Floor & \multicolumn{2}{c}{Batched, $R=6$, $k_0=64$} & \multicolumn{2}{c}{Per-merge, $T_{\max}=768$} & \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n"
                r"$\varepsilon$ & $k_{\min}$ & $\sigma$ & $\tau$ & $b$ & $\tau$ & Ratio of $\tau$",
                rows)


if __name__ == "__main__":
    md = ["# Numbers quoted in the report",
          "", "Generated by scripts/make_report_assets.py. Format: mean ± sd [min, max] (n seeds)."]
    fig_vcurve(md); fig_laplace(md); fig_audit(md); fig_plane(md); fig_canary(md); table_misc(md); tables()
    fig_support(md); fig_nsweep(md); fig_batched(md); table_floor()
    (ROOT / "report" / "numbers.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
