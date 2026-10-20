#!/usr/bin/env python
"""Report figures for DP-BPE. Writes PNGs to figures/.

Palette: validated categorical slots (blue/orange/aqua/yellow), light surface.
Aqua and yellow sit under 3:1 contrast on this surface, so every mark that uses
them carries a visible value label (the relief rule).
"""
import json, glob, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)

SURFACE = "#fcfcfb"; INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#8a8982"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#d8d7d2", "grid.color": "#ebeae5", "grid.linewidth": 0.8,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
})

def load(tag):
    p = ROOT / "results" / f"{tag}.json"
    return json.load(open(p)) if p.exists() else None

ATTACKS = [("attack_frequency_estimation", "Frequency Estimation", BLUE),
           ("attack_vocab_overlap_causal", "Causal (substring-filtered)", ORANGE),
           ("attack_vocab_overlap", "Vocabulary Overlap (Jaccard)", AQUA),
           ("attack_vocab_overlap_hitrate", "Hit-rate variant", YELLOW)]


# ---------------------------------------------------------------- Figure 1
def fig_roc():
    d = load("dec-smiles-G1-V8192")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    lo = 1e-4
    for key, label, c in ATTACKS:
        r = d.get(key)
        if not r: continue
        fpr = np.maximum(np.array(r["fpr"]), lo); tpr = np.maximum(np.array(r["tpr"]), lo)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{label}  (AUC {r['auc']:.3f})",
                solid_capstyle="round")
    ax.plot([lo, 1], [lo, 1], color=MUTED, lw=1, ls=(0, (4, 3)), label="chance", zorder=0)
    ax.axvline(0.01, color=MUTED, lw=1, ls=":", zorder=0)
    ax.annotate("1% FPR", xy=(0.01, lo*2.2), xytext=(0.013, lo*2.2),
                color=INK2, fontsize=9, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Record-level MIA on an undefended BPE tokenizer\nZINC-250k SMILES, one molecule per candidate, V=8192")
    ax.grid(True, which="major", zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.text(0.5, -0.02, "Log-log ROC following Carlini et al. (2022): the low-FPR corner is what matters.",
             ha="center", color=MUTED, fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG/"fig1_roc_record_level.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure 2
# Three series only: the hit-rate variant tracks Jaccard to within 0.002
# everywhere, so plotting it adds no information and collides its labels.
ATTACKS3 = ATTACKS[:3]

def fig_attacks():
    confs = [("dec-smiles-G1-V4096", "SMILES V=4096\nfrontier 4 records"),
             ("dec-smiles-G1-V8192", "SMILES V=8192\nfrontier 2 records"),
             ("dec-logs-G1-C0", "Logs V=4096\nfrontier 30")]
    data = [(lab, load(t)) for t, lab in confs]
    data = [(l, d) for l, d in data if d]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    w = 0.26
    for ax, (metric, mlabel, ref, top) in zip(axes, [
            ("auc", "AUC", 0.5, 0.80), ("tpr_at_1pct_fpr", "TPR @ 1% FPR", 0.01, 0.21)]):
        x = np.arange(len(data))
        for i, (key, label, c) in enumerate(ATTACKS3):
            vals = [d.get(key, {}).get(metric, 0) for _, d in data]
            pos = x + (i - 1) * w
            ax.bar(pos, vals, w*0.86, color=c, label=label, zorder=3, linewidth=0)
            for pp, v in zip(pos, vals):
                ax.text(pp, v + top*0.018, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=8, color=INK2, zorder=4)
        ax.axhline(ref, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.text(len(data)-0.42, ref, " chance", va="center", color=MUTED, fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in data], fontsize=9)
        ax.set_ylabel(mlabel); ax.set_title(mlabel, pad=10)
        ax.grid(True, axis="y", zorder=0); ax.set_axisbelow(True)
        ax.set_ylim(0, top)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("The attack that works at record level is not the one that works at corpus level",
                 fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout(); fig.savefig(FIG/"fig2_attack_comparison.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure 3
def fig_granularity():
    Gs, jac, hit = [], [], []
    for g in [1, 2, 5, 20, 50, 100, 200]:
        d = load(f"clean-gran-G{g}")
        if not d: continue
        Gs.append(g); jac.append(d["attack_vocab_overlap"]["auc"])
        hit.append(d["attack_vocab_overlap_hitrate"]["auc"])
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(Gs, jac, color=BLUE, lw=2, marker="o", ms=6, label="Vocabulary Overlap (Jaccard)")
    ax.plot(Gs, hit, color=ORANGE, lw=2, marker="s", ms=6, label="Hit-rate variant")
    d = load("dec-smiles-G1-V4096")
    if d:
        fe = d["attack_frequency_estimation"]["auc"]
        ax.plot([1], [fe], marker="D", ms=9, color=AQUA, zorder=5, linestyle="none")
        ax.annotate(f"Frequency Estimation at G=1: {fe:.3f}\n(a different attack, shown for contrast)",
                    xy=(1, fe), xytext=(1.45, 0.633), color=INK2, fontsize=8.5, va="top",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(1.05, 0.5015, "chance", ha="left", va="bottom", color=MUTED, fontsize=8.5)
    ax.set_ylim(0.488, 0.645)
    ax.set_xscale("log"); ax.set_xticks(Gs); ax.set_xticklabels([str(g) for g in Gs])
    ax.set_xlabel("Candidate unit size G (records)"); ax.set_ylabel("AUC")
    ax.set_title("Vocabulary Overlap only switches on above ~50 records per candidate")
    ax.grid(True, zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.text(0.5, -0.03, "SMILES, N=20,000, V=4096, 32 shadows. G=1 is the record-level threat model; "
             "G=200 approximates Tong et al.'s corpus-slice setting.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig3_granularity.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure 4
def fig_frontier():
    pts = []
    for tag, lab, contrib in [("dec-smiles-G1-V4096", "SMILES V=4096", 1),
                              ("dec-smiles-G1-V8192", "SMILES V=8192", 1),
                              ("dec-logs-G1-C0", "Logs V=4096 (repeats=5)", 5)]:
        d = load(tag)
        if not d: continue
        tail = d.get("merge_frontier_counts_tail") or []
        if not tail: continue
        frontier = float(np.median(tail))
        pts.append((contrib/frontier, d["attack_frequency_estimation"]["auc"], lab, frontier, contrib))
    if not pts: return
    pts.sort()
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.scatter(xs, ys, s=110, color=BLUE, zorder=3, linewidth=0)
    for x, y, lab, fr, c in pts:
        ax.annotate(f"{lab}\n{c}/{fr:.0f} = {x:.2f}  |  AUC {y:.3f}", xy=(x, y),
                    xytext=(6, -4), textcoords="offset points",
                    fontsize=8.5, color=INK2, va="top")
    ax.axhline(0.5, color=MUTED, lw=1, ls=":", zorder=0)
    ax.set_xlabel("Record's own contribution ÷ merge frontier count")
    ax.set_ylabel("Frequency Estimation AUC")
    ax.set_title("Record-level leakage tracks one ratio, across corpora")
    ax.grid(True, zorder=0); ax.set_axisbelow(True)
    ax.set_xlim(0, max(xs)*1.95); ax.set_ylim(0.48, max(ys)*1.06)
    fig.text(0.5, -0.03, "The merge frontier is the support of the last merges. When a single record is a large "
             "share of it,\nthat record's presence decides whether a token exists at all.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig4_frontier_mechanism.png", bbox_inches="tight"); plt.close(fig)


for f in (fig_roc, fig_attacks, fig_granularity, fig_frontier):
    try:
        f(); print("ok:", f.__name__)
    except Exception as e:
        print("FAIL:", f.__name__, type(e).__name__, e)
print("\n".join(f"  {p.name}  {p.stat().st_size//1024}KB" for p in sorted(FIG.glob('*.png'))))


# ---------------------------------------------------------------- Figure 5
def fig_worstcase():
    """Leakage vs vocabulary size at record level. Two panels, never a dual axis."""
    rows = []
    for V in [4096, 8192, 16384, 32768, 65536, 131072]:
        d = load(f"worst-V{V}") or load(f"vcurve-V{V}") or load(f"dec-smiles-G1-V{V}")
        if not d or not d.get("attack_frequency_estimation"):
            continue
        r = d["attack_frequency_estimation"]
        tail = d.get("merge_frontier_counts_tail") or []
        # Plot REALISED vocabulary, not requested: past ~49K, BPE exhausts the
        # candidate pairs in this corpus, so V=64K and V=128K are the same
        # tokenizer and must not appear as two points.
        realised = d["utility"]["vocab_size"]
        rows.append((realised, r["auc"], r["tpr_at_1pct_fpr"],
                     float(np.median(tail)) if tail else np.nan,
                     d["utility"]["bytes_per_token"]))
    seen, dedup = set(), []
    for row in rows:
        if row[0] not in seen:
            seen.add(row[0]); dedup.append(row)
    rows = sorted(dedup)
    if len(rows) < 2:
        return
    V, auc, tpr, fr, bpt = map(np.array, zip(*rows))
    saturated = V[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for ax, y, lab, ref, c in [(axes[0], auc, "AUC", 0.5, BLUE),
                               (axes[1], tpr, "TPR @ 1% FPR", 0.01, ORANGE)]:
        ax.plot(V, y, color=c, lw=2, marker="o", ms=7)
        for xi, yi in zip(V, y):
            ax.annotate(f"{yi:.3f}", xy=(xi, yi), xytext=(0, 9),
                        textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK2)
        ax.axhline(ref, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
        ax.set_xscale("log", base=2); ax.set_xticks(V)
        ax.set_xticklabels([(f"{v/1024:.0f}K" if v % 1024 == 0 else f"{v/1024:.1f}K*")
                            for v in V], fontsize=9)
        ax.set_xlabel("Realised vocabulary size"); ax.set_ylabel(lab); ax.set_title(lab, pad=10)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        ax.set_ylim(0, 1.16)
        ax.text(V[-1], ref, "chance ", va="bottom", ha="right", color=MUTED, fontsize=8.5)
    fig.suptitle("Record-level leakage under Frequency Estimation becomes near-total as V grows",
                 fontsize=12.5, fontweight="bold", y=1.03)
    sub = "  ".join(f"{v/1024:.0f}K:frontier {f:.0f}" for v, f in zip(V, fr) if np.isfinite(f))
    fig.text(0.5, -0.045,
             f"SMILES, N=20,000, single-record candidates.   {sub}\n"
             f"*{saturated:,} is where BPE exhausts the candidate pairs in this corpus: "
             f"requesting V=64K or V=128K yields the same tokenizer.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig5_worstcase_vocab.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure 6
def fig_laplace(prefix="lap-V8192-b", V=8192, undef="dec-smiles-G1-V8192", out="fig6_laplace_tradeoff.png"):
    bs = ["0.25", "0.5", "1", "2", "5", "10", "25", "100", "500"]
    rows = []
    for b in bs:
        d = load(f"{prefix}{b}")
        if not d or not d.get("attack_frequency_estimation"):
            continue
        r = d["attack_frequency_estimation"]; u = d["utility"]
        rows.append((float(b), r["auc"], r["tpr_at_1pct_fpr"],
                     u["bytes_per_token"], (d.get("accountant") or {}).get("best", np.nan)))
    if len(rows) < 2:
        return
    b, auc, tpr, bpt, eps = map(np.array, zip(*rows))
    d0 = load(undef)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))

    ax = axes[0]
    ax.plot(b, auc, color=BLUE, lw=2, marker="o", ms=6, label="AUC")
    ax.plot(b, tpr, color=ORANGE, lw=2, marker="s", ms=6, label="TPR @ 1% FPR")
    if d0:
        r0 = d0["attack_frequency_estimation"]
        ax.axhline(r0["auc"], color=BLUE, lw=1, ls=(0, (4, 3)))
        ax.axhline(r0["tpr_at_1pct_fpr"], color=ORANGE, lw=1, ls=(0, (4, 3)))
        ax.text(b[-1], r0["auc"], " undefended", ha="right", va="bottom", color=BLUE, fontsize=8)
        ax.text(b[-1], r0["tpr_at_1pct_fpr"], " undefended", ha="right", va="bottom",
                color=ORANGE, fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Laplace scale b"); ax.set_ylabel("attack success")
    ax.set_title("Attack success vs noise", pad=10)
    ax.grid(True, zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="center left", frameon=False, fontsize=9)

    ax = axes[1]
    ax.plot(bpt, tpr, color=BLUE, lw=1.6, ls=(0, (4, 3)), zorder=1)
    ax.scatter(bpt, tpr, s=90, color=BLUE, zorder=3, linewidth=0)
    for xi, yi, bi in zip(bpt, tpr, b):
        ax.annotate(f"b={bi:g}", xy=(xi, yi), xytext=(5, 5), textcoords="offset points",
                    fontsize=8, color=INK2)
    if d0:
        r0 = d0["attack_frequency_estimation"]; u0 = d0["utility"]
        ax.scatter([u0["bytes_per_token"]], [r0["tpr_at_1pct_fpr"]], s=120, color=ORANGE,
                   zorder=4, marker="D", linewidth=0)
        ax.annotate("undefended", xy=(u0["bytes_per_token"], r0["tpr_at_1pct_fpr"]),
                    xytext=(5, -12), textcoords="offset points", fontsize=8.5, color=ORANGE)
    ax.set_xlabel("bytes per token  (utility, higher is better)")
    ax.set_ylabel("TPR @ 1% FPR  (leakage, lower is better)")
    ax.set_title("Privacy-utility trade-off", pad=10)
    ax.grid(True, zorder=0); ax.set_axisbelow(True)
    fig.suptitle(f"Naive Laplace DP-BPE at V={V}: utility falls, low-FPR leakage does not",
                 fontsize=12.5, fontweight="bold", y=1.03)
    fig.text(0.5, -0.04, "Down-and-right is good in the right panel. The curve moves left "
             "(worse utility) without moving down (less leakage).",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/out, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure 7
def fig_clipping():
    rows = []
    for C in [0, 1, 4]:
        d = load(f"logs-N6000-C{C}")
        if not d or not d.get("attack_frequency_estimation"):
            continue
        r = d["attack_frequency_estimation"]
        tail = d.get("merge_frontier_counts_tail") or []
        rows.append((C, r["auc"], r["tpr_at_1pct_fpr"],
                     float(np.median(tail)) if tail else np.nan,
                     d["utility"]["bytes_per_token"]))
    if not rows:
        return
    C, auc, tpr, fr, bpt = map(np.array, zip(*rows))
    x = np.arange(len(C)); w = 0.34
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.bar(x - w/2, auc, w*0.9, color=BLUE, label="Freq-Est AUC", zorder=3, linewidth=0)
    ax.bar(x + w/2, tpr, w*0.9, color=ORANGE, label="TPR @ 1% FPR", zorder=3, linewidth=0)
    for xi, a_, t_ in zip(x, auc, tpr):
        ax.text(xi - w/2, a_ + 0.015, f"{a_:.3f}", ha="center", fontsize=8.5, color=INK2)
        ax.text(xi + w/2, t_ + 0.015, f"{t_:.3f}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"C={c}\n(frontier {f:.0f})" if c else f"no clipping\n(frontier {f:.0f})"
                        for c, f in zip(C, fr)], fontsize=9)
    ax.set_ylabel("attack success"); ax.set_ylim(0, 0.88)
    ax.set_title("Clipping does not reduce leakage — and raises it at low FPR")
    ax.grid(True, axis="y", zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(0.5, -0.04, "Synthetic logs, N=6,000, V=4096, repeats=5. Clipping compresses the count "
             "scale, so the\nmerge frontier falls from 10 records to 3 and each one becomes more pivotal.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig7_clipping.png", bbox_inches="tight"); plt.close(fig)


for f in (fig_worstcase, fig_laplace, fig_clipping):
    try:
        f(); print("ok:", f.__name__)
    except Exception as e:
        print("FAIL:", f.__name__, type(e).__name__, e)


# ---------------------------------------------------------------- Figure 8
def fig_audit():
    """Claimed epsilon (accountant, an UPPER bound) vs audited epsilon (a LOWER
    bound from the measured attack). Where the lower bound exceeds the claimed
    upper bound, the accounting is refuted, not merely loose."""
    import sys
    sys.path.insert(0, str(ROOT))
    from dpbpe.accountant import empirical_epsilon_lower_bound as elb
    bs = ["0.5", "1", "2", "5", "10", "25", "100", "500"]
    rows = []
    for b in bs:
        d = load(f"lapbig-V32768-b{b}")
        if not d or not d.get("attack_frequency_estimation"):
            continue
        r = d["attack_frequency_estimation"]; a = d.get("accountant") or {}
        rows.append((float(b), a.get("best", np.nan),
                     elb(r["tpr_at_1pct_fpr"], 0.01, 10000, 10000, delta=1e-6),
                     d["utility"]["bytes_per_token"]))
    if len(rows) < 2:
        return
    b, claimed, audited, bpt = map(np.array, zip(*rows))

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    ax = axes[0]
    ax.plot(b, claimed, color=BLUE, lw=2, marker="o", ms=6,
            label="claimed ε  (accountant upper bound)")
    ax.plot(b, audited, color=ORANGE, lw=2, marker="s", ms=6,
            label="audited ε ≥  (measured lower bound, 95% CI)")
    bad = claimed < audited
    if bad.any():
        ax.fill_between(b, claimed, audited, where=bad, color=ORANGE, alpha=0.18,
                        zorder=0, linewidth=0)
        i = int(np.argmax(bad))
        ax.annotate("accounting refuted:\nclaimed ε below the\naudited lower bound",
                    xy=(b[i], np.sqrt(claimed[i]*audited[i])), xytext=(-105, 28),
                    textcoords="offset points", fontsize=8.5, color=INK2,
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Laplace scale b"); ax.set_ylabel("ε  (log scale)")
    ax.set_title("Claimed vs audited privacy loss", pad=10)
    ax.grid(True, which="major", zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)

    ax = axes[1]
    ax.plot(bpt, audited, color=ORANGE, lw=1.6, ls=(0, (4, 3)), zorder=1)
    ax.scatter(bpt, audited, s=90, color=ORANGE, zorder=3, linewidth=0)
    # Selective labels only: the small-b points sit on top of one another.
    for xi, yi, bi in zip(bpt, audited, b):
        if bi in (0.5, 10, 100, 500):
            ax.annotate(f"b={bi:g}", xy=(xi, yi), xytext=(6, 6),
                        textcoords="offset points", fontsize=8.5, color=INK2)
    d0 = load("worst-V32768")
    if d0:
        r0 = d0["attack_frequency_estimation"]
        y0 = elb(r0["tpr_at_1pct_fpr"], 0.01, 10000, 10000, delta=1e-6)
        ax.scatter([d0["utility"]["bytes_per_token"]], [y0], s=120, color=BLUE,
                   marker="D", zorder=4, linewidth=0)
        ax.annotate("undefended", xy=(d0["utility"]["bytes_per_token"], y0),
                    xytext=(-20, -16), textcoords="offset points",
                    fontsize=8.5, color=BLUE)
    ax.set_xlabel("bytes per token  (utility, higher is better)")
    ax.set_ylabel("audited ε ≥  (lower is better)")
    ax.set_title("What the noise actually buys", pad=10)
    ax.grid(True, zorder=0); ax.set_axisbelow(True)
    fig.suptitle("The naive mechanism's privacy accounting does not survive an audit",
                 fontsize=12.5, fontweight="bold", y=1.03)
    fig.text(0.5, -0.05,
             "Any (ε,δ)-DP mechanism obeys TPR ≤ e^ε·FPR + δ, so a measured attack certifies ε ≥ ln((TPR−δ)/FPR).\n"
             "The accountant covers only the merge-selection queries; it does not account for the "
             "data-dependent candidate set, which is why it understates ε.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig8_epsilon_audit.png", bbox_inches="tight"); plt.close(fig)


try:
    fig_audit(); print("ok: fig_audit")
except Exception as e:
    print("FAIL: fig_audit", type(e).__name__, e)
try:
    fig_laplace(prefix="lap-V8192-b", V=8192, undef="dec-smiles-G1-V8192",
                out="fig6_laplace_tradeoff.png")
    fig_laplace(prefix="lapbig-V32768-b", V=32768, undef="worst-V32768",
                out="fig9_laplace_worstcase.png")
    print("ok: fig_laplace x2")
except Exception as e:
    print("FAIL: fig_laplace", type(e).__name__, e)


# ---------------------------------------------------------------- Figure 10
def fig_shadows():
    """Shadow count vs attack strength at fixed V. Frequency Estimation is drawn
    as a flat reference because it uses no shadow tokenizers at all."""
    rows = []
    for S in [16, 32, 64, 128]:
        d = load(f"shadowsweep-V16384-S{S}") or (load("shadows128-V16384") if S == 128 else None)
        if not d:
            continue
        g = lambda k, m: (d.get(k) or {}).get(m, np.nan)
        rows.append((S, g("attack_vocab_overlap", "auc"),
                     g("attack_vocab_overlap_causal", "auc"),
                     g("attack_vocab_overlap", "tpr_at_1pct_fpr"),
                     g("attack_vocab_overlap_causal", "tpr_at_1pct_fpr")))
    if len(rows) < 2:
        return
    S, vo, ca, vo_t, ca_t = map(np.array, zip(*rows))
    fe = load("worst-V16384") or load("vcurve-V16384")
    fe_auc = fe["attack_frequency_estimation"]["auc"] if fe else np.nan
    fe_tpr = fe["attack_frequency_estimation"]["tpr_at_1pct_fpr"] if fe else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    for ax, (y_vo, y_ca, y_fe, lab, ref) in zip(axes, [
            (vo, ca, fe_auc, "AUC", 0.5),
            (vo_t, ca_t, fe_tpr, "TPR @ 1% FPR", 0.01)]):
        ax.plot(S, y_ca, color=ORANGE, lw=2, marker="s", ms=7, label="Causal (substring-filtered)")
        ax.plot(S, y_vo, color=AQUA, lw=2, marker="o", ms=7, label="Vocabulary Overlap (Jaccard)")
        if np.isfinite(y_fe):
            ax.axhline(y_fe, color=BLUE, lw=2, ls=(0, (5, 3)))
            ax.text(S[0], y_fe, " Frequency Estimation (uses no shadows)",
                    va="bottom", ha="left", color=BLUE, fontsize=8.5)
        ax.axhline(ref, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
        ax.text(S[-1], ref, "chance ", va="bottom", ha="right", color=MUTED, fontsize=8.5)
        for xi, yi in zip(S, y_ca):
            ax.annotate(f"{yi:.3f}", xy=(xi, yi), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
        ax.set_xscale("log", base=2); ax.set_xticks(S)
        ax.set_xticklabels([str(s) for s in S], fontsize=9)
        ax.set_xlabel("number of shadow tokenizers"); ax.set_ylabel(lab)
        ax.set_title(lab, pad=10)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        ax.set_ylim(0, max(1.0, float(np.nanmax([y_fe, np.nanmax(y_ca)])) * 1.25))
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle("The shadow-based attacks were power-limited, not blind",
                 fontsize=12.5, fontweight="bold", y=1.03)
    fig.text(0.5, -0.045,
             "SMILES, N=20,000, V=16,384, single-record candidates. Tong et al. use 128 shadows; our earlier "
             "runs used 32.\nFrequency Estimation needs none, which is why it is a flat line here and why it "
             "stays the cheapest strong attack.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig10_shadow_scaling.png", bbox_inches="tight"); plt.close(fig)


try:
    fig_shadows(); print("ok: fig_shadows")
except Exception as e:
    print("FAIL: fig_shadows", type(e).__name__, e)


# ---------------------------------------------------------------- Figure 11
def fig_frontier_plane():
    """Every mechanism in one privacy-utility plane, against the vanilla-V curve.

    The vanilla curve is what a practitioner gets for free by choosing a smaller
    vocabulary. A mechanism only earns its complexity if it sits BELOW that
    curve (same utility, less leakage). This is the plot that decides it.
    """
    import glob, os

    def grab(pat):
        out = []
        for f in sorted(glob.glob(str(ROOT / "results" / pat))):
            d = json.load(open(f))
            r = d.get("attack_frequency_estimation")
            if not r:
                continue
            u = d["utility"]
            out.append((u["bytes_per_token"], r["tpr_at_1pct_fpr"], u["vocab_size"]))
        return sorted(out)

    van = grab("ctrl-vanilla-V*.json") + grab("worst-V*.json")
    van = sorted({(round(v, 4), t, s) for v, t, s in van})
    thr = grab("thr-V32768-b1-*.json") + grab("thr-V32768-b5-*.json")
    lap = grab("lapbig-V32768-b*.json")
    vex = grab("vexp2-cap1-eps*.json") + grab("vexp-BASELINE-4096.json")
    if not van:
        return

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    vx = [p[0] for p in van]; vy = [max(p[1], 3e-3) for p in van]
    ax.plot(vx, vy, color=MUTED, lw=2, zorder=2, label="plain BPE, varying vocabulary size")
    ax.scatter(vx, vy, s=42, color=MUTED, zorder=3, linewidth=0)
    for lbl, pts, c, mk in [("thresholded partition selection", thr, ORANGE, "s"),
                            ("iterative Laplace (V=32768)", lap, BLUE, "o"),
                            ("vocabulary expansion", vex, AQUA, "^")]:
        if not pts:
            continue
        ax.scatter([p[0] for p in pts], [max(p[1], 3e-3) for p in pts],
                   s=85, color=c, marker=mk, zorder=4, linewidth=0, label=lbl)
    d0 = load("worst-V32768")
    if d0:
        ax.annotate("undefended\nV=32,768",
                    xy=(d0["utility"]["bytes_per_token"],
                        d0["attack_frequency_estimation"]["tpr_at_1pct_fpr"]),
                    xytext=(-78, -6), textcoords="offset points",
                    fontsize=8.5, color=INK2)
    ax.axhline(0.01, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(3.3, 0.0105, "chance (1%)", fontsize=8.5, color=MUTED, va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("bytes per token   (utility, higher is better)")
    ax.set_ylabel("TPR @ 1% FPR   (leakage, lower is better)")
    ax.set_title("No mechanism beats simply choosing a smaller vocabulary")
    ax.grid(True, which="major", zorder=0); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.text(0.5, -0.06,
             "A mechanism earns its complexity only by sitting BELOW the grey curve: same compression, less leakage.\n"
             "Thresholded points lie on it — their privacy comes from the vocabulary size they stop at, not from the noise.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG/"fig11_mechanism_plane.png", bbox_inches="tight"); plt.close(fig)


try:
    fig_frontier_plane(); print("ok: fig_frontier_plane")
except Exception as e:
    print("FAIL: fig_frontier_plane", type(e).__name__, e)
