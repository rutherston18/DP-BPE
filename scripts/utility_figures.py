#!/usr/bin/env python
"""Figures for the utility study (report/figures/util_*.pdf|png).

Style and palette follow scripts/make_report_assets.py (slots 1-4 of the
validated reference palette, in fixed order, each with its own marker so
identity never rests on colour alone).
"""
import csv, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
SURFACE = "#ffffff"; INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#8a8982"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#c9c8c3", "grid.color": "#ebeae5", "grid.linewidth": 0.7,
    "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 5.5,
})

# family -> (label, colour, marker); plain BPE is the grey reference curve
FAM = {
    "plain": ("plain BPE, V swept", INK2, "."),
    "clip1": ("plain BPE, clipped C=1", MUTED, "x"),
    "batched": ("batched rounds (DP, proved)", BLUE, "o"),
    "batchedD": ("batched, conflict-free (DP, proved)", "#6250d6", "v"),
    "lap": ("Laplace on every merge (not DP)", ORANGE, "s"),
    "noisythr": ("per-merge noisy threshold (DP, proved)", AQUA, "^"),
    "thr": ("Laplace + threshold (not proved)", YELLOW, "D"),
}
DOMAINS = [("smiles", "SMILES (molecule)"), ("bgl-line", "BGL (log line)")]


def load_rows():
    rows = list(csv.DictReader(open(ROOT / "results" / "utility_table.csv")))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def scatter_families(ax, rows, xk, yk):
    for fam, (label, c, mk) in FAM.items():
        sub = [r for r in rows if r["family"] == fam and isinstance(r.get(xk), float)
               and isinstance(r.get(yk), float)]
        if not sub:
            continue
        sub.sort(key=lambda r: r["vocab_size"])
        xs, ys = [r[xk] for r in sub], [r[yk] for r in sub]
        if fam == "plain":
            ax.plot(xs, ys, color=c, marker=".", lw=1.3, label=label, zorder=2)
        else:
            ax.plot(xs, ys, ls="none", marker=mk, color=c, markeredgecolor=SURFACE,
                    markeredgewidth=0.7, label=label, zorder=3)


def fig_validation(rows, lm_key, metrics):
    """Each intrinsic metric against the LM yardstick, one row per domain."""
    fig, axes = plt.subplots(len(DOMAINS), len(metrics), figsize=(2.3 * len(metrics), 2.3 * len(DOMAINS)),
                             squeeze=False)
    for i, (dom, dlabel) in enumerate(DOMAINS):
        sub = [r for r in rows if r["domain"] == dom and isinstance(r.get(lm_key), float)]
        for j, (mk, mlabel) in enumerate(metrics):
            ax = axes[i][j]
            pts = [r for r in sub if isinstance(r.get(mk), float)]
            scatter_families(ax, pts, mk, lm_key)
            if len(pts) > 3:
                rho = stats.spearmanr([r[mk] for r in pts], [r[lm_key] for r in pts])[0]
                ax.text(0.97, 0.95, f"ρ = {rho:+.2f}", transform=ax.transAxes, ha="right", va="top",
                        color=INK, fontsize=8)
            if i == len(DOMAINS) - 1:
                ax.set_xlabel(mlabel)
            if j == 0:
                ax.set_ylabel(f"{dlabel}\nLM bits per byte")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return fig


def fig_frontier(rows, ukey, ulabel, lower_is_better):
    """Privacy against a utility measure, the analogue of the report's Figure 8."""
    fig, axes = plt.subplots(1, len(DOMAINS), figsize=(7.2, 3.0), squeeze=False)
    for j, (dom, dlabel) in enumerate(DOMAINS):
        ax = axes[0][j]
        sub = [r for r in rows if r["domain"] == dom and isinstance(r.get(ukey), float)]
        for r in sub:
            r["_tpr"] = 100 * r["tpr"]
        scatter_families(ax, sub, ukey, "_tpr")
        ax.set_yscale("log")
        ax.axhline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        if lower_is_better:
            ax.invert_xaxis()
        ax.set_xlabel(ulabel + (" (right = better)" if lower_is_better else " (higher = better)"))
        ax.set_title(dlabel)
        if j == 0:
            ax.set_ylabel("Members caught at 1% FPR (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return fig


def fig_support(rows):
    """Plain BPE: low-support tokens fill much of the vocabulary but carry little held-out text."""
    fig, axes = plt.subplots(1, len(DOMAINS), figsize=(7.2, 2.8), squeeze=False)
    for j, (dom, dlabel) in enumerate(DOMAINS):
        ax = axes[0][j]
        sub = sorted([r for r in rows if r["domain"] == dom and r["family"] == "plain"],
                     key=lambda r: r["vocab_size"])
        V = [r["vocab_size"] for r in sub]
        for k, c, mk in ((5, BLUE, "o"), (10, ORANGE, "s")):
            ax.plot(V, [100 * r[f"vocab_frac_support_lt{k}"] for r in sub], color=c, marker=mk,
                    markeredgecolor=SURFACE, label=f"share of learned tokens in < {k} records")
            ax.plot(V, [100 * r[f"heldout_byte_share_support_lt{k}"] for r in sub], color=c,
                    marker=mk, ls=(0, (4, 2)), markeredgecolor=SURFACE,
                    label=f"share of held-out bytes they cover")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Vocabulary size V")
        ax.set_title(dlabel)
        if j == 0:
            ax.set_ylabel("%")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    return fig


def kmin(eps, delta=1e-6):
    import math
    return math.ceil(math.log(1 + (math.exp(eps) - 1) / (2 * delta)) / eps)


def fig_support_curve(rows, ukeys):
    """Utility of plain clipped BPE stopped at support k (grey curve), with the
    DP floor k_min(eps) marked and the batched trainers placed at their threshold."""
    fig, axes = plt.subplots(len(ukeys), len(DOMAINS), figsize=(7.2, 2.6 * len(ukeys)), squeeze=False)
    for i, (uk, ulabel, lower_better) in enumerate(ukeys):
        for j, (dom, dlabel) in enumerate(DOMAINS):
            ax = axes[i][j]
            sup = sorted([r for r in rows if r["domain"] == dom and r["family"] == "supp"
                          and isinstance(r.get(uk), float)], key=lambda r: r["frontier"])
            if sup:
                ax.plot([r["frontier"] for r in sup], [r[uk] for r in sup], color=INK2, marker=".",
                        lw=1.3, label="plain BPE (C=1) stopped at support k", zorder=2)
            for fam, c, mk, lab in (("batched", BLUE, "o", "batched rounds (DP), at its threshold τ"),
                                    ("batchedD", "#6250d6", "v", "batched, conflict-free (DP), at τ")):
                pts = [r for r in rows if r["domain"] == dom and r["family"] == fam
                       and isinstance(r.get(uk), float)]
                for r in pts:
                    ax.plot([r["tau"]], [r[uk]], ls="none", marker=mk, color=c, markeredgecolor=SURFACE,
                            markeredgewidth=0.7, label=lab, zorder=3)
                    ax.annotate(f"ε={r['target_eps']:g}", (r["tau"], r[uk]), xytext=(4, 3),
                                textcoords="offset points", fontsize=6.5, color=INK2)
            for e in (1, 8):
                ax.axvline(kmin(e), color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
                ax.text(kmin(e), 0.02, f" k_min, ε={e}", transform=ax.get_xaxis_transform(),
                        fontsize=6.5, color=INK2, rotation=90, va="bottom")
            ax.set_xscale("log")
            if lower_better:
                ax.invert_yaxis()
            if i == len(ukeys) - 1:
                ax.set_xlabel("support a token needs (records)")
            if i == 0:
                ax.set_title(dlabel)
            if j == 0:
                ax.set_ylabel(ulabel)
    h, l = axes[0][0].get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return fig


def main():
    rows = load_rows()
    lm_key = sys.argv[1] if len(sys.argv) > 1 else "lm_bpb_data_s0"
    metrics = [("bytes_per_token", "bytes per token"),
               ("unigram_bits_per_byte", "unigram code length (bits/byte)"),
               ("renyi2.5_efficiency", "Rényi efficiency (α=2.5)"),
               ("learned_used25_frac", "learned tokens seen ≥25×"),
               ("unit_split_rate", "units cut by a token boundary")]
    save(fig_validation(rows, lm_key, metrics), f"util_validation_{lm_key}")
    save(fig_frontier(rows, lm_key, "LM bits per byte", True), f"util_frontier_{lm_key}")
    save(fig_frontier(rows, "unigram_bits_per_byte", "unigram code length (bits/byte)", True),
         "util_frontier_ucl")
    save(fig_frontier(rows, "kn3_bits_per_byte_20k", "trigram code length at 20k records (bits/byte)", True),
         "util_frontier_kn3")
    save(fig_support(rows), "util_support")
    save(fig_support_curve(rows, [("bytes_per_token", "bytes per token", False),
                                  ("kn3_bits_per_byte_20k", "trigram code length\n@20k (bits/byte)", True),
                                  (lm_key, "LM bits per byte", True)]), f"util_support_curve_{lm_key}")


if __name__ == "__main__":
    main()


def fig_group_canaries():
    """Group planted secrets on BGL lines: share learned against the number of
    member records that contain the secret."""
    import glob
    runs = [("gcan-bgl-line-plain-V16384-seed1", "plain BPE, V=16,384", INK2, "."),
            ("gcan-bgl-line-plain-V4096-seed1", "plain BPE, V=4,096", MUTED, "x"),
            ("gcan-bgl-line-clip1-V16384-seed1", "clipped C=1, V=16,384", ORANGE, "s"),
            ("gcan-bgl-line-clip1-V4096-seed1", "clipped C=1, V=4,096", YELLOW, "D"),
            ("gcan-bgl-line-batched-eps8-seed1", "batched DP, ε=8", BLUE, "o"),
            ("gcan-bgl-line-batched-eps1-seed1", "batched DP, ε=1", AQUA, "^"),
            ("gcan-bgl-line-noisythr-eps8-seed1", "per-merge DP, ε=8", "#6250d6", "v")]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for tag, label, c, mk in runs:
        f = ROOT / "results" / f"{tag}.json"
        if not f.exists():
            continue
        g = json.load(open(f)).get("group_canaries") or {}
        pm = g.get("per_member_copies", {})
        # pool member-copy counts into log2 bins so each point has enough secrets
        bins = {}
        for m, v in pm.items():
            m = int(m)
            if m == 0:
                continue
            b = 2 ** int(np.floor(np.log2(m)))
            n0, l0 = bins.get(b, (0, 0.0))
            bins[b] = (n0 + v["n"], l0 + v["learned"] * v["n"])
        xs = sorted(bins)
        ax.plot(xs, [100 * bins[x][1] / bins[x][0] for x in xs], color=c, marker=mk,
                markeredgecolor=SURFACE, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("member records containing the secret (binned)")
    ax.set_ylabel("secrets learned (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    return fig


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "gcanary":
    save(fig_group_canaries(), "util_group_canaries")


def fig_validation_conv(proto="converged20k"):
    """Converged LM bits per byte against bytes per token and TCL@N, per corpus."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import validate_measure as vm
    rows = vm.load(proto)
    budget = "20k" if "20k" in proto else "100k"
    doms = [d for d, _ in DOMAINS if any(r["domain"] == d for r in rows)]
    metrics = [("bytes_per_token", "bytes per token (higher = better)"),
               (f"kn3_bits_per_byte_{budget}", f"TCL@{budget} (bits/byte, lower = better)")]
    fig, axes = plt.subplots(len(doms), 2, figsize=(7.2, 2.9 * len(doms)), squeeze=False)
    fams = {"plain": FAM["plain"], "batched": FAM["batched"], "batchedD": FAM["batchedD"],
            "lap": FAM["lap"], "thr": FAM["thr"], "noisythr": FAM["noisythr"],
            "supp": ("plain BPE, C=1, stopped at support k", MUTED, "x")}
    for i, dom in enumerate(doms):
        sub = [r for r in rows if r["domain"] == dom]
        for j, (k, lab) in enumerate(metrics):
            ax = axes[i][j]
            for fam, (flab, c, mk) in fams.items():
                pts = sorted([r for r in sub if r["family"] == fam and r.get(k) is not None],
                             key=lambda r: r.get("vocab_size", 0))
                if not pts:
                    continue
                if fam == "plain":
                    ax.plot([r[k] for r in pts], [r["lm"] for r in pts], color=c, marker=".", label=flab)
                else:
                    ax.plot([r[k] for r in pts], [r["lm"] for r in pts], ls="none", marker=mk, color=c,
                            markeredgecolor=(c if mk == "x" else SURFACE), label=flab)
            # same set as the validation table: raw bytes counted in the statistic, not drawn
            pts = [r for r in sub if r.get(k) is not None]
            sign = 1 if k == "bytes_per_token" else -1
            rho = stats.spearmanr([sign * r[k] for r in pts], [-r["lm"] for r in pts])[0]
            ax.text(0.03, 0.95, f"rank agreement with the model: {rho:+.2f} (n={len(pts)})", transform=ax.transAxes,
                    va="top", fontsize=8, color=INK)
            ax.set_xlabel(lab)
            if j == 0:
                ax.set_ylabel(f"{dict(DOMAINS)[dom]}\nconverged LM bits/byte")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.0, "The raw-byte baseline is counted in each statistic but not drawn.", ha="center",
             fontsize=7.5, color=INK2)
    return fig


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "conv":
    save(fig_validation_conv(sys.argv[3] if len(sys.argv) > 3 else "converged20k"),
         f"util_validation_{sys.argv[3] if len(sys.argv) > 3 else 'converged20k'}")
