#!/usr/bin/env python3
"""
clustered_selection.py -- conformal selection with clustered (class-pooled) p-values.

Motivation: class-specific (Mondrian) p-values need many calibration cells per
predicted class; with tens of fine-grained types (HLCA, 50 types) most classes
have too few and nothing is accepted. Following clustered conformal prediction
(Ding, Angelopoulos, Bates, Jordan, Tibshirani, NeurIPS 2023), predicted classes
whose score behaviour is similar are pooled:

  1. Split the labelled target calibration cells at random: a fraction gamma is
     used only to build clusters, the rest only to compute p-values (so the
     clustering is independent of the cells that produce p-values).
  2. For each predicted class with >= n_min clustering cells, embed it by the
     quantiles (0.1,...,0.9) of its confidence scores and its error rate.
  3. k-means the embedded classes into M clusters; classes with < n_min cells
     go to a "null" cluster that uses all p-value cells (marginal p-value).
  4. p-value of test cell j = conformal p-value against p-value cells whose
     predicted class lies in the cluster of j's predicted class.
  5. One Benjamini-Hochberg step over all test cells.

Also: select_per_class_fallback = class-specific p-values where a class has
>= min_cal cells, cell-level (marginal) p-values otherwise.
"""
import numpy as np
from conformal_selection import conformal_pvalues, benjamini_hochberg

QS = np.linspace(0.1, 0.9, 9)


def _kmeans(X, M, rng, n_iter=100, n_init=10):
    """Lloyd's k-means with k-means++ initialisation and n_init restarts (numpy only;
    the inputs are at most a few dozen class summaries)."""
    X = np.asarray(X, float); n = len(X)
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        C = X[[rng.integers(n)]]
        while len(C) < M:                                    # k-means++ seeding
            d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1).min(1)
            C = np.vstack([C, X[rng.choice(n, p=d2 / d2.sum()) if d2.sum() > 0 else rng.integers(n)]])
        for _ in range(n_iter):
            lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(M)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = lab, inertia
    return best


def cluster_classes(s, wrong, pred, n_min=10, M=None, rng=None, n_pv=None, per_cluster=200):
    """Return dict class -> cluster id (-1 = null cluster)."""
    rng = rng or np.random.default_rng(0)
    classes, counts = np.unique(pred, return_counts=True)
    ok = classes[counts >= n_min]
    out = {c: -1 for c in classes}
    if len(ok) < 2:
        return out
    X = np.array([np.r_[np.quantile(s[pred == c], QS), wrong[pred == c].mean()] for c in ok])
    if M is None:   # enough p-value cells per cluster: about per_cluster on average
        M = max(1, min(len(ok) // 2, int((n_pv or len(s)) // per_cluster)))
    M = min(M, len(ok))
    lab = _kmeans(X, M, rng) if M > 1 else np.zeros(len(ok), int)
    out.update({c: int(l) for c, l in zip(ok, lab)})
    return out


def select_clustered(s_cal, wrong_cal, pred_cal, s_test, pred_test, q,
                     gamma=0.3, n_min=10, M=None, seed=0, per_cluster=200):
    rng = np.random.default_rng(seed)
    n = len(s_cal)
    is_clu = rng.random(n) < gamma
    cmap = cluster_classes(s_cal[is_clu], wrong_cal[is_clu], pred_cal[is_clu], n_min, M, rng,
                          n_pv=(~is_clu).sum(), per_cluster=per_cluster)
    sc, wc, pc = s_cal[~is_clu], wrong_cal[~is_clu], pred_cal[~is_clu]
    gcal = np.array([cmap.get(c, -1) for c in pc])
    gtest = np.array([cmap.get(c, -1) for c in pred_test])
    p = np.ones(len(s_test))
    for g in np.unique(gtest):
        mt = gtest == g
        mc = np.ones(len(sc), bool) if g == -1 else (gcal == g)
        if mc.sum() == 0:
            continue
        p[mt] = conformal_pvalues(sc[mc], wc[mc], s_test[mt])
    return benjamini_hochberg(p, q)


def select_per_class_fallback(s_cal, wrong_cal, pred_cal, s_test, pred_test, q, min_cal=20):
    p = conformal_pvalues(s_cal, wrong_cal, s_test)          # marginal default
    for k in np.unique(pred_test):
        mt, mc = pred_test == k, pred_cal == k
        if mc.sum() >= min_cal:
            p[mt] = conformal_pvalues(s_cal[mc], wrong_cal[mc], s_test[mt])
    return benjamini_hochberg(p, q)


def demo(n_rep=300, q=0.05, k=3, K=40, seed=0, per_cluster=(100, 200, 400)):
    """Many-class simulation: K classes, few calibration cells per class."""
    from conformal_selection import _simulate, select_cell_level, select_per_class_global, summarise
    rng = np.random.default_rng(seed)
    res = {}
    for _ in range(n_rep):
        dt, yt, pt, st = _simulate(rng, n_donors=3 + k, K=K, shift=1.0, mean_cells=300)
        cal, te = dt < k, dt >= k
        wt = pt != yt
        sel = {"cell-level": select_cell_level(st[cal], wt[cal], st[te], q),
               "class-specific": select_per_class_global(st[cal], wt[cal], pt[cal], st[te], pt[te], q),
               "class-specific + marginal fallback": select_per_class_fallback(st[cal], wt[cal], pt[cal], st[te], pt[te], q),
               **{f"clustered ({pc}/cluster)": select_clustered(st[cal], wt[cal], pt[cal], st[te], pt[te], q,
                                             seed=int(rng.integers(1 << 30)), per_cluster=pc) for pc in per_cluster}}
        for m, a in sel.items():
            res.setdefault(m, []).append(summarise(a, wt[te], pt[te]))
    print(f"simulation: K={K} classes, {k} labelled target donors, q={q}, {n_rep} reps")
    for m, v in res.items():
        f = np.array([r["fdp"] for r in v]); t = np.array([r["throughput"] for r in v])
        print(f"{m:38s} FDR {f.mean():.3f} +/- {2*f.std(ddof=1)/np.sqrt(len(f)):.3f}  throughput {t.mean():.3f}")


if __name__ == "__main__":
    import sys
    demo(k=int(sys.argv[1]) if len(sys.argv) > 1 else 3)
