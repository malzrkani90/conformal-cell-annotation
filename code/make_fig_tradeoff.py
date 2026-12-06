#!/usr/bin/env python3
"""Figure 5 (trade-off) and the matched-FDR table.
Usage: make_fig_tradeoff.py <tradeoff_dev.csv.gz> <tradeoff_ext.csv.gz> <outdir>
Curves: realised FDR vs throughput as the nominal level q (or the fixed MSP threshold)
varies, means over draws and then over the five representations, k = 10.
The oracle rows of the trade-off file (per-draw FDP <= q) are not used.
Matched-FDR table: per cohort x representation x k, throughput of each procedure at a
realised FDR of 0.05, by linear interpolation along its mean curve (NA if the curve never
reaches 0.05). For the fixed MSP thresholds this is the best single threshold chosen in
hindsight with the test labels: a reference, not an achievable procedure."""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = pd.concat([pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])]); OUT = sys.argv[3]
D = D[~D.method.str.startswith("oracle")]
os.makedirs(OUT, exist_ok=True)
ANAME = {"kidney": "Kidney", "lupus": "Lupus (SLE)", "covid": "COVID-19", "hlca": "Lung (HLCA)",
         "sead": "Brain, dementia (SEA-AD)\nexternal", "ra": "Rheumatoid arthritis\nexternal"}
PR = [("MSP fixed threshold", "MSP, fixed thresholds 0.5–0.995 (no calibration)", "#000000", ":", "x"),
      ("MSP threshold tuned on target donors", "MSP threshold tuned on target donors", "#E69F00", "-", "s"),
      ("conformal, target cell-level", "Conformal, cell-level", "#D55E00", "-", "o"),
      ("conformal, target clustered", "Conformal, clustered", "#009E73", "-", "^"),
      ("conformal, target class-specific", "Conformal, class-specific", "#0072B2", "-", "D")]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "legend.fontsize": 6.5})
Q = 0.05
m = D.groupby(["dataset", "rep", "k", "method", "level"]).agg(FDR=("fdp", "mean"), thr=("thr", "mean")).reset_index()

# matched-FDR table
rows = []
for (ds, rep, k), g in m.groupby(["dataset", "rep", "k"]):
    r = dict(dataset=ds, rep=rep, k=k)
    for meth, *_ in PR:
        c = g[g.method == meth].sort_values("level")
        if meth == "MSP fixed threshold":
            c = c.sort_values("level", ascending=False)
        x, y = c.FDR.values, c.thr.values
        x = np.maximum.accumulate(x); y = np.maximum.accumulate(y)
        r[meth] = float(np.interp(Q, x, y)) if (x.min() <= Q <= x.max()) else np.nan
    rows.append(r)
T = pd.DataFrame(rows)
T.round(4).to_csv(os.path.join(OUT, "matched_fdr_throughput.csv"), index=False)

# figure, k = 10, mean over representations
order = ["kidney", "lupus", "covid", "hlca", "sead", "ra"]
fig, axs = plt.subplots(2, 3, figsize=(7.08, 4.6), constrained_layout=True)
mm = m[m.k == 10].groupby(["dataset", "method", "level"])[["FDR", "thr"]].mean().reset_index()
for i, (ax, ds) in enumerate(zip(axs.flat, order)):
    g = mm[mm.dataset == ds]
    for meth, lab, col, ls, mk in PR:
        c = g[g.method == meth].sort_values("level")
        ax.plot(c.FDR, 100 * c.thr, ls=ls, color=col, lw=1.0, marker=mk, ms=2.5, mew=0.6, label=lab,
                mfc="white" if mk in ("o", "^", "D", "s") else col)
        if meth.startswith("conformal") or meth.startswith("MSP threshold tuned"):
            p = c[np.isclose(c.level, Q)]
            ax.plot(p.FDR, 100 * p.thr, marker=mk, ms=4, color=col, mfc=col, ls="none")
    ax.axvline(Q, color="#666666", lw=0.6, ls="--")
    ax.set_xlim(0, min(0.21, max(0.08, g.FDR.max() + 0.01))); ax.set_ylim(0, 102)
    ax.set_title(ANAME[ds], loc="left")
    ax.text(-0.22, 1.08, "abcdef"[i], transform=ax.transAxes, fontweight="bold", fontsize=9, va="top")
    ax.set_xlabel("Realised FDR"); ax.set_ylabel("Cells accepted (%)")
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
    fig.savefig(os.path.join(OUT, f"fig5_tradeoff.{ext}"), bbox_inches="tight", **kw)
print(T.groupby(["dataset", "k"])[[p[0] for p in PR]].mean().round(3).to_string())
