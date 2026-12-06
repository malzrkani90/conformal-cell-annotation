#!/usr/bin/env python3
"""Publication figures (v4): Okabe-Ito palette, Arial-metric font, vector PDF + 600 dpi PNG.
Usage: make_figs_v4.py <settings.csv> <draws.csv> <outdir>
Fig 1 design; Fig 2 FDR (development atlases) + donor vs random-cell diagnostic;
Fig 3 throughput vs budget; Fig 4 external validation (sead, ra)."""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

S = pd.read_csv(sys.argv[1]); D = pd.read_csv(sys.argv[2]); OUT = sys.argv[3]
os.makedirs(OUT, exist_ok=True)
Q = 0.05
REPS = ["PCA-50", "scVI", "Geneformer (fine-tuned)", "TF-Sapiens", "TF-Exemplar"]
RLAB = {"Geneformer (fine-tuned)": "Geneformer (fine-tuned; upper bound)"}
COL = dict(zip(REPS, ["#000000", "#009E73", "#E69F00", "#0072B2", "#CC79A7"]))
ANAME = {"kidney": "Kidney", "lupus": "Lupus (SLE)", "covid": "COVID-19", "hlca": "Lung (HLCA)",
         "sead": "Brain, dementia (SEA-AD)", "ra": "Rheumatoid arthritis"}
PROC = [("MSP >= 0.90", "MSP ≥ 0.90"),
        ("MSP threshold tuned on target donors", "MSP threshold\ntuned on target donors"),
        ("conformal, reference calibration", "Conformal,\nreference calibration"),
        ("conformal, target cell-level", "Conformal, target,\ncell-level"),
        ("conformal, target clustered", "Conformal, target,\nclustered"),
        ("conformal, target class-specific", "Conformal, target,\nclass-specific")]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "legend.fontsize": 6.5})
W2 = 7.08  # double-column width, inches (180 mm)


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)


def letter(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def fdr_panel(ax, ds, k, show_y=True, xmax=None):
    x = S[(S.k == k) & (S.dataset == ds)]
    for i, (m, _) in enumerate(PROC):
        for l, rp in enumerate(REPS):
            r = x[(x.method == m) & (x.rep == rp)]
            if r.empty:
                continue
            r = r.iloc[0]; y = i + (l - 2) * 0.13
            if r.verdict == "no acceptance":
                ax.text(0.003, y, "×", color=COL[rp], fontsize=6, va="center", ha="center")
                continue
            ex = r.verdict == "exceeds"
            ax.errorbar(r.FDR, y, xerr=1.96 * r.se, fmt="o", ms=2.8, color=COL[rp], lw=0.7, capsize=0,
                        mfc=COL[rp] if not ex else "white", mec=COL[rp], mew=0.8)
    ax.axvline(Q, ls=(0, (3, 2)), c="#B22222", lw=0.8)
    ax.set_yticks(range(len(PROC))); ax.set_yticklabels([p[1] for p in PROC] if show_y else [])
    ax.set_ylim(-0.6, len(PROC) - 0.4); ax.invert_yaxis()
    for i in range(len(PROC)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", zorder=0, lw=0)
    ax.set_title(ANAME[ds], loc="left"); ax.set_xlabel("FDR (95% CI)")
    if xmax:
        ax.set_xlim(0, xmax)


def legend_reps(fig, y=-0.02, extra=()):
    h = [plt.Line2D([], [], color=COL[r], marker="o", ls="", ms=3.5, label=RLAB.get(r, r)) for r in REPS]
    h += list(extra)
    fig.legend(handles=h, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, y))


VERD = [plt.Line2D([], [], color="grey", marker="o", ls="", ms=3.5, mfc="white", label="open: FDR exceeds q (lower 95% limit > q)"),
        plt.Line2D([], [], color="grey", marker="$×$", ls="", ms=4, label="no cell accepted")]

# ------------------------------------------------------------------ Figure 1: design
fig, ax = plt.subplots(figsize=(W2, 2.5)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 42)
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec="#666", lw=0.6))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7, fontweight="bold")
    ax.text(x + w / 2, y + h - 6.5, body, ha="center", va="top", fontsize=6.3, linespacing=1.35)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.7, mutation_scale=7))
box(0.5, 24, 21, 16, "Reference", "healthy donors\n70% train · 30% held out", "#E8F0F8")
box(0.5, 2, 21, 18, "Target", "diseased donors\nk = 1, 3, 10 labelled\nremaining donors unseen", "#FBEDE7")
box(26, 24, 21, 16, "Representations", "PCA-50 · scVI · Geneformer\nTF-Sapiens · TF-Exemplar", "#EFEFEF")
box(51.5, 24, 19, 16, "Linear probe", "logistic regression\nscore = max softmax", "#EFEFEF")
box(26, 2, 44.5, 18, "Selection at q = 0.05 on unseen diseased donors",
    "without target labels: MSP ≥ 0.90 ·\nreference-calibrated conformal\n"
    "with k labelled donors: tuned MSP threshold ·\nconformal cell-level, class-specific, clustered", "#FFF6DC")
box(75, 2, 24.5, 38, "Evaluation", "500 draws of labelled\ndonors per setting\n\nFDR, 95% CI, P(FDP > q)\nverdict: within q /\nnot distinguishable / exceeds\nthroughput\n\n4 development cohorts\n2 external cohorts\n(frozen protocol)", "#EAF5EA")
arrow(22, 32, 25.5, 32); arrow(47.5, 32, 51, 32); arrow(61, 23.6, 55, 20.4)
arrow(22, 11, 25.5, 11); arrow(71, 11, 74.5, 11)
save(fig, "fig1_design")

# ------------------------------------------------------------------ Figure 2
fig = plt.figure(figsize=(W2, 4.3))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.75], hspace=0.55, wspace=0.12)
for j, ds in enumerate(["kidney", "lupus", "covid", "hlca"]):
    ax = fig.add_subplot(gs[0, j]); fdr_panel(ax, ds, 10, show_y=(j == 0), xmax=0.25)
    if j == 0:
        letter(ax, "a", x=-0.95)
sub = gs[1, :].subgridspec(1, 2, wspace=0.3, width_ratios=[1.25, 1]); axb = fig.add_subplot(sub[0]); axc = fig.add_subplot(sub[1])
pairs = [("conformal, target cell-level", "diagnostic: random-cell calibration, cell-level", "Cell-level"),
         ("conformal, target clustered", "diagnostic: random-cell calibration, clustered", "Clustered")]
x3 = S[S.k == 3]
MK = {"kidney": "o", "lupus": "s", "covid": "^", "hlca": "D"}
for i, (m_d, m_r, lab) in enumerate(pairs):
    for j, ds in enumerate(["kidney", "lupus", "covid", "hlca"]):
        for rp in REPS:
            fd = x3[(x3.method == m_d) & (x3.dataset == ds) & (x3.rep == rp)].FDR.iloc[0]
            fr = x3[(x3.method == m_r) & (x3.dataset == ds) & (x3.rep == rp)].FDR.iloc[0]
            xo = i * 2.6 + (j - 1.5) * 0.1
            axb.plot([xo, xo + 1], [fd, fr], c=COL[rp], lw=0.4, alpha=0.7)
            axb.scatter([xo, xo + 1], [fd, fr], marker=MK[ds], color=COL[rp], s=7, lw=0)
    axb.text(i * 2.6 + 0.5, 0.074, lab, ha="center", fontsize=7, fontweight="bold")
axb.axhline(Q, ls=(0, (3, 2)), c="#B22222", lw=0.8)
axb.set_xticks([0, 1, 2.6, 3.6]); axb.set_xticklabels(["by donor", "random cells"] * 2)
axb.set_ylim(0.01, 0.078); axb.set_ylabel("FDR, k = 3"); axb.set_xlim(-0.5, 4.1)
letter(axb, "b", x=-0.12)
axb.legend(handles=[plt.Line2D([], [], color="grey", marker=MK[d], ls="", ms=3.5, label=ANAME[d]) for d in MK],
           frameon=False, ncol=2, loc="lower left", fontsize=6)
# panel c: P(FDP > q) for target procedures at k = 10 (deployment-level risk)
mm = [("conformal, target cell-level", "cell-level"), ("conformal, target clustered", "clustered"),
      ("conformal, target class-specific", "class-specific"), ("MSP threshold tuned on target donors", "tuned MSP")]
x10 = S[(S.k == 10) & S.dataset.isin(["kidney", "lupus", "covid", "hlca"]) & (S.verdict != "no acceptance")]
for i, (m, lab) in enumerate(mm):
    v = x10[x10.method == m]
    for _, r in v.iterrows():
        axc.scatter(i + np.random.default_rng(hash((r.dataset, r.rep)) % 999).uniform(-0.25, 0.25), r.p_over,
                    color=COL[r.rep], marker=MK[r.dataset], s=8, lw=0)
axc.set_xticks(range(len(mm))); axc.set_xticklabels([m[1] for m in mm])
axc.set_ylabel("P(FDP > q), k = 10"); axc.set_ylim(-0.02, 1.0)
letter(axc, "c", x=-0.12)
legend_reps(fig, y=0.03, extra=VERD)
save(fig, "fig2_fdr")

# ------------------------------------------------------------------ Figure 3
def thr_panel(ax, ds):
    ks = [1, 3, 10]
    for rp in REPS:
        for m, ls in (("conformal, target class-specific", "-"), ("conformal, target clustered", (0, (3, 1.5)))):
            x = S[(S.dataset == ds) & (S.rep == rp) & (S.method == m)].set_index("k").loc[ks]
            ax.plot(ks, x.thr, ls=ls, c=COL[rp], lw=1.0 if ls == "-" else 0.8)
            if ls == "-":
                q = D[(D.dataset == ds) & (D.rep == rp) & (D.method == m)].groupby("k").thr.quantile([0.1, 0.9]).unstack().loc[ks]
                ax.fill_between(ks, q[0.1], q[0.9], color=COL[rp], alpha=0.09, lw=0)
            for kk, r in x.iterrows():
                st = dict(exceeds=dict(marker="X", s=16, color=COL[rp]),
                          **{"near q": dict(marker="o", s=10, facecolor="white", edgecolor=COL[rp], lw=0.7)}).get(
                    r.verdict, dict(marker="o", s=6, color=COL[rp]))
                ax.scatter(kk, r.thr, zorder=3, **st)
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.minorticks_off()
    ax.set_title(ANAME[ds], loc="left"); ax.set_xlabel("Labelled diseased donors"); ax.set_ylim(-0.02, 1.0)

TH = [plt.Line2D([], [], color="grey", ls="-", label="class-specific (band: 10th–90th percentile)"),
      plt.Line2D([], [], color="grey", ls=(0, (3, 1.5)), label="clustered"),
      plt.Line2D([], [], color="grey", marker="X", ls="", ms=4, label="FDR exceeds q"),
      plt.Line2D([], [], color="grey", marker="o", mfc="white", ls="", ms=3.5, label="not distinguishable from q")]
fig, axs = plt.subplots(1, 4, figsize=(W2, 2.2), sharey=True)
for ax, ds in zip(axs, ["kidney", "lupus", "covid", "hlca"]):
    thr_panel(ax, ds)
axs[0].set_ylabel("Fraction of cells accepted (q = 0.05)")
legend_reps(fig, y=-0.08, extra=TH)
save(fig, "fig3_budget")

# ------------------------------------------------------------------ Figure 4: external validation
ext = [d for d in ["sead", "ra"] if d in set(S.dataset)]
if ext:
    fig = plt.figure(figsize=(W2, 2.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.8, 0.8], wspace=0.35)
    for j, ds in enumerate(ext):
        ax = fig.add_subplot(gs[0, j]); fdr_panel(ax, ds, 10, show_y=(j == 0))
        ax.set_xlim(0, max(0.1, S[(S.dataset.isin(ext)) & (S.k == 10)].hi95.max() * 1.1))
        if j == 0:
            letter(ax, "a", x=-1.0)
    for j, ds in enumerate(ext):
        ax = fig.add_subplot(gs[0, 2 + j]); thr_panel(ax, ds)
        if j == 0:
            ax.set_ylabel("Fraction accepted"); letter(ax, "b", x=-0.3, y=1.1)
    legend_reps(fig, y=-0.08, extra=VERD + TH[:3])
    save(fig, "fig4_external")
print("ok")
