#!/usr/bin/env python3
"""Development stage: choose the clustered-selection settings on SIMULATED data only.

Candidates: clustered with per_cluster in {100,200,400,800}; adaptive rule
(class-specific if >= tau of test cells have a predicted class with >= m
calibration cells, else clustered) with tau in {0.5, 0.8, 0.9}, m in {20, 50, 100}.
Pre-declared criterion: among candidates whose one-sided 95% upper bound of FDR
is <= q in EVERY simulated setting, pick the one with the highest mean throughput.
"""
import sys, itertools, json
import numpy as np, pandas as pd
from multiprocessing import Pool
from conformal_selection import _simulate, select_cell_level, select_per_class_global, summarise
from clustered_selection import select_clustered
from rules import frac_calibratable

Q = 0.05
PCS = (100, 200, 400, 800)
TAUS = (0.5, 0.8, 0.9)
MINCALS = (20, 50, 100)


def one(args):
    K, k, rep = args
    rng = np.random.default_rng(10_000 * K + 100 * k + rep)
    dt, yt, pt, st = _simulate(rng, n_donors=3 + k, K=K, shift=1.0, mean_cells=300)
    cal, te = dt < k, dt >= k
    wt = pt != yt
    out = []
    a = select_per_class_global(st[cal], wt[cal], pt[cal], st[te], pt[te], Q)
    out.append(("class-specific", summarise(a, wt[te])))
    a = select_cell_level(st[cal], wt[cal], st[te], Q)
    out.append(("cell-level", summarise(a, wt[te])))
    clu = {}
    for pc in PCS:
        clu[pc] = select_clustered(st[cal], wt[cal], pt[cal], st[te], pt[te], Q, seed=rep, per_cluster=pc)
        out.append((f"clustered/{pc}", summarise(clu[pc], wt[te])))
    cs = select_per_class_global(st[cal], wt[cal], pt[cal], st[te], pt[te], Q)
    for mc in MINCALS:
        f = frac_calibratable(pt[cal], pt[te], mc)
        for pc, tau in itertools.product(PCS, TAUS):
            out.append((f"adaptive/{pc}/{tau}/{mc}", summarise(cs if f >= tau else clu[pc], wt[te])))
    return [dict(K=K, k=k, rep=rep, method=m, fdp=r["fdp"], thr=r["throughput"]) for m, r in out]


if __name__ == "__main__":
    n_rep = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    jobs = [(K, k, r) for K in (8, 20, 40) for k in (1, 3, 10) for r in range(n_rep)]
    with Pool(4) as p:
        rows = [x for chunk in p.imap_unordered(one, jobs, chunksize=20) for x in chunk]
    df = pd.DataFrame(rows)
    df.to_csv("dev_sim_raw.csv", index=False)
    g = df.groupby(["method", "K", "k"]).agg(F=("fdp", "mean"), se=("fdp", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                                              T=("thr", "mean")).reset_index()
    g["ub"] = g.F + 1.645 * g.se
    g.to_csv("dev_sim_summary.csv", index=False)
    s = g.groupby("method").agg(max_ub=("ub", "max"), mean_thr=("T", "mean"), max_F=("F", "max")).sort_values("mean_thr", ascending=False)
    print(s.round(4).head(15).to_string())
    ok = s[s.max_ub <= Q]
    print("\nCHOSEN:", ok.index[0] if len(ok) else None)
    pd.set_option("display.width", 200)
    keep = g.method.isin(["cell-level", "class-specific"] + [m for m in g.method.unique() if m.startswith("clustered")] + list(ok.index[:3]))
    print(g[keep].pivot_table(index="method", columns=["K", "k"], values="F").round(3).to_string())
    print(g[keep].pivot_table(index="method", columns=["K", "k"], values="T").round(3).to_string())
