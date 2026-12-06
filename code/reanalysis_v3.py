#!/usr/bin/env python3
"""
reanalysis_v3.py -- validation stage of the v3 revision.

Re-runs every selection procedure on the cached probe outputs (v2_<atlas>_scores.npz:
confidence score, predicted label and error indicator of every cell for every
representation) with N random draws of k labelled diseased calibration donors.
No model is refitted. The clustered/adaptive settings are fixed beforehand on
simulated data only (dev_sim.py) and passed on the command line unchanged.

Also a diagnostic: calibration cells drawn at random from ALL diseased cells
(ignoring donors), same number of cells as the donor draw. If the small FDR
excess of pooled procedures disappears there, it is due to donor dependence.

    python3 reanalysis_v3.py --dir aim_A --draws 500 --per-cluster 100 --tau 0.9 --min-cal 100 --out v3_draws.csv
"""
import argparse, os, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
from conformal_selection import select_msp, select_cell_level, select_per_class_global
from clustered_selection import select_clustered
from rules import frac_calibratable

REPS = ["PCA-50", "scVI", "Geneformer (fine-tuned)", "TF-Sapiens", "TF-Exemplar"]
Q = 0.05
DSIDX = ["kidney", "lupus", "covid", "hlca", "sead", "ra"]
A = None


def stats(acc, wrong):
    n = int(acc.sum())
    return dict(n_acc=n, thr=acc.mean(), fdp=(acc & wrong).sum() / max(n, 1))


def plugin_threshold(s_cal, w_cal, q):
    """Empirical (plug-in) threshold: smallest calibration score t such that the error
    proportion among calibration cells with score >= t is <= q. No finite-sample guarantee."""
    o = np.argsort(-s_cal); ss, ww = s_cal[o], w_cal[o]
    fdp = np.cumsum(ww) / np.arange(1, len(ss) + 1)
    ok = np.nonzero(fdp <= q)[0]
    return ss[ok.max()] if len(ok) else np.inf


def job(args):
    ds, rname, k = args
    d = np.load(os.path.join(A.dir, f"{A.prefix}_{ds}_scores.npz"), allow_pickle=True)
    donor, target, src_cal = d["donor"], d["target"], d["src_cal"]
    s, wrong, pred = d[f"{rname}|s"], d[f"{rname}|wrong"].astype(bool), d[f"{rname}|pred"]
    tgt_all = np.nonzero(np.isin(donor, target))[0]
    rng = np.random.default_rng([1, REPS.index(rname), k, DSIDX.index(ds)])
    rows = []
    for r in range(A.draws):
        tp = rng.permutation(target)
        cal, te = np.isin(donor, tp[:k]), np.isin(donor, tp[k:])
        sc, wc, pc = s[cal], wrong[cal], pred[cal]
        st, wt, pt = s[te], wrong[te], pred[te]
        seed = int(rng.integers(1 << 30))
        sel = {"MSP >= 0.90": select_msp(st),
               "conformal, reference calibration": select_cell_level(s[src_cal], wrong[src_cal], st, Q),
               "MSP threshold tuned on target donors": st >= plugin_threshold(sc, wc, Q),
               "conformal, target cell-level": select_cell_level(sc, wc, st, Q),
               "conformal, target class-specific": select_per_class_global(sc, wc, pc, st, pt, Q)}
        clu = select_clustered(sc, wc, pc, st, pt, Q, seed=seed, per_cluster=A.per_cluster)
        sel["conformal, target clustered"] = clu
        fc = frac_calibratable(pc, pt, A.min_cal)
        sel["conformal, target adaptive"] = sel["conformal, target class-specific"] if fc >= A.tau else clu
        # diagnostic: same number of calibration cells, drawn at random across all diseased cells
        if k == 3:
            perm = rng.permutation(tgt_all); n_c = int(cal.sum())
            ci, ti = perm[:n_c], perm[n_c:]
            for name, fn in (("cell-level", lambda: select_cell_level(s[ci], wrong[ci], s[ti], Q)),
                             ("clustered", lambda: select_clustered(s[ci], wrong[ci], pred[ci], s[ti], pred[ti], Q,
                                                                     seed=seed, per_cluster=A.per_cluster))):
                rows.append(dict(dataset=ds, rep=rname, k=k, r=r, method=f"diagnostic: random-cell calibration, {name}",
                                 frac_calibratable=np.nan, **stats(fn(), wrong[ti])))
        for m, acc in sel.items():
            rows.append(dict(dataset=ds, rep=rname, k=k, r=r, method=m,
                             frac_calibratable=fc if m.endswith("adaptive") else np.nan, **stats(acc, wt)))
    return rows


def init(a):
    global A
    A = a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--per-cluster", type=int, required=True); ap.add_argument("--tau", type=float, required=True); ap.add_argument("--min-cal", type=int, required=True)
    ap.add_argument("--datasets", default="kidney,lupus,covid,hlca"); ap.add_argument("--prefix", default="v2"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = list(itertools.product(a.datasets.split(","), REPS, (1, 3, 10)))
    with Pool(4, initializer=init, initargs=(a,)) as p:
        rows = [x for chunk in p.imap_unordered(job, jobs) for x in chunk]
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows))
