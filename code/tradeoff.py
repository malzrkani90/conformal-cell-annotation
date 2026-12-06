#!/usr/bin/env python3
"""
tradeoff.py -- error/acceptance trade-off curves from the cached probe outputs.

For each cohort, representation and budget k, B random draws of k labelled diseased
calibration donors (seeded as in reanalysis_v3.py, with a different stream id).
Every procedure is run over a grid of nominal levels q, giving realised FDR and
throughput on the remaining diseased donors:
  conformal cell-level, class-specific (global BH) and clustered selection; MSP threshold
  tuned on the calibration donors (plug-in).
Two threshold-only references that need no level:
  fixed MSP thresholds t in a grid (no calibration),
  oracle global threshold: for each test set, the best throughput reachable at each
  realised FDR by thresholding the confidence score using the TEST labels (an upper
  envelope for any single-threshold rule, not an achievable procedure).
    python3 tradeoff.py --dir DIR --prefix v2 --datasets kidney,lupus,covid,hlca --draws 100 --out tradeoff_dev.csv
"""
import argparse, os
import numpy as np, pandas as pd
from multiprocessing import Pool
from conformal_selection import select_cell_level, select_per_class_global
from clustered_selection import select_clustered
from reanalysis_v3 import plugin_threshold, REPS, DSIDX

QS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
TS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995]
A = None


def job(args):
    ds, rname, k = args
    d = np.load(os.path.join(A.dir, f"{A.prefix}_{ds}_scores.npz"), allow_pickle=True)
    donor, target = d["donor"], d["target"]
    s, wrong, pred = d[f"{rname}|s"], d[f"{rname}|wrong"].astype(bool), d[f"{rname}|pred"]
    rng = np.random.default_rng([7, REPS.index(rname), k, DSIDX.index(ds)])
    rows = []
    for r in range(A.draws):
        tp = rng.permutation(target)
        cal, te = np.isin(donor, tp[:k]), np.isin(donor, tp[k:])
        sc, wc, pc, st, wt, pt = s[cal], wrong[cal], pred[cal], s[te], wrong[te], pred[te]
        seed = int(rng.integers(1 << 30))
        def add(method, level, acc):
            n = int(acc.sum())
            rows.append(dict(dataset=ds, rep=rname, k=k, r=r, method=method, level=level,
                             thr=acc.mean(), fdp=(acc & wt).sum() / max(n, 1)))
        for q in QS:
            add("conformal, target cell-level", q, select_cell_level(sc, wc, st, q))
            add("conformal, target class-specific", q, select_per_class_global(sc, wc, pc, st, pt, q))
            add("conformal, target clustered", q, select_clustered(sc, wc, pc, st, pt, q, seed=seed, per_cluster=A.per_cluster))
            add("MSP threshold tuned on target donors", q, st >= plugin_threshold(sc, wc, q))
        for t in TS:
            add("MSP fixed threshold", t, st >= t)
        o = np.argsort(-st); cfdp = np.cumsum(wt[o]) / np.arange(1, len(o) + 1)
        for q in QS:   # oracle: largest prefix with realised FDP <= q
            ok = np.nonzero(cfdp <= q)[0]; n = ok.max() + 1 if len(ok) else 0
            rows.append(dict(dataset=ds, rep=rname, k=k, r=r, method="oracle global threshold (test labels)",
                             level=q, thr=n / len(st), fdp=cfdp[n - 1] if n else 0.0))
    return rows


def init(a):
    global A
    A = a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--prefix", default="v2")
    ap.add_argument("--datasets", default="kidney,lupus,covid,hlca"); ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--ks", default="3,10"); ap.add_argument("--per-cluster", type=int, default=100)
    ap.add_argument("--procs", type=int, default=3); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(ds, rn, int(k)) for ds in a.datasets.split(",") for rn in REPS for k in a.ks.split(",")]
    with Pool(a.procs, initializer=init, initargs=(a,)) as p:
        res = p.map(job, jobs)
    pd.DataFrame([x for r in res for x in r]).to_csv(a.out, index=False)
