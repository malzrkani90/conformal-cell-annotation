#!/usr/bin/env python3
"""
conformal_selection.py  (prototype for Aim A: certified automatic annotation)

Question: which cells can a frozen-embedding classifier label automatically,
with a guaranteed false discovery rate (FDR) among the accepted labels, after a
shift to new donors / disease / technology?

Method: conformal selection (Jin & Candes, JMLR 2023, "Selection by prediction
with conformal p-values") applied to the event "the predicted label is correct".

  For each cell, s(x) = a confidence score (default: max softmax probability).
  Null hypothesis H_j: the predicted label of test cell j is WRONG.
  Calibration cells come from the TARGET domain (a few labelled target donors).
  Conformal p-value (only wrong calibration cells can count against j):

      p_j = (1 + #{i in cal : wrong_i and s_i >= s_j}) / (n_cal + 1)

  Benjamini-Hochberg at level q over the test p-values -> accepted set.
  Under exchangeability of calibration and test cells, FDR <= q (finite sample).

Variants implemented
  * cell-level      : the textbook procedure above (exchangeable cells).
  * donor-weighted  : every calibration DONOR gets equal total weight
                      (weight 1/(D * n_d) per cell). Cells of one donor are not
                      independent; this variant targets donor-level
                      exchangeability. Its guarantee is NOT yet proven here;
                      it must be checked empirically (Hypothesis 2 of the plan).
  * per-class BH    : p-values computed against calibration cells with the
                      same PREDICTED label, BH run within each predicted class
                      (targets FDR within every class; the overall FDR can
                      exceed q, see the demo).
  * per-class p, global BH : class-specific p-values, one BH over all cells
                      (targets the overall FDR).
  * msp-threshold   : baseline used in practice (accept if MSP >= t).

Only numpy is needed. Run `python3 conformal_selection.py` for a simulation
that shows the baseline losing FDR control under shift and the conformal
procedure keeping it.
"""
import numpy as np


# ------------------------------------------------------------------ p-values
def conformal_pvalues(s_cal, wrong_cal, s_test, w_cal=None):
    """Conformal p-values for H_j: 'prediction j is wrong'.

    s_cal, s_test : confidence scores (higher = more confident)
    wrong_cal     : bool array, True where the calibration prediction is wrong
    w_cal         : optional non-negative weights for calibration cells
                    (None = equal weights = the exact Jin-Candes p-value)
    """
    s_cal = np.asarray(s_cal, float); s_test = np.asarray(s_test, float)
    wrong_cal = np.asarray(wrong_cal, bool)
    n = len(s_cal)
    if w_cal is None:
        w_cal = np.ones(n)
    w_cal = np.asarray(w_cal, float)
    w_cal = w_cal * n / w_cal.sum()               # rescale to sum n, so 1 test "point" = weight 1
    sw, ww = s_cal[wrong_cal], w_cal[wrong_cal]
    order = np.argsort(sw)
    sw, ww = sw[order], ww[order]
    tail = np.concatenate([np.cumsum(ww[::-1])[::-1], [0.0]])   # weight with score >= value
    idx = np.searchsorted(sw, s_test, side="left")
    return (1.0 + tail[idx]) / (n + 1.0)


def benjamini_hochberg(p, q):
    """Boolean mask of rejections (= accepted labels) at FDR level q."""
    p = np.asarray(p, float); m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    out = np.zeros(m, bool); out[o[:k]] = True
    return out


# ------------------------------------------------------------- procedures
def select_cell_level(s_cal, wrong_cal, s_test, q):
    return benjamini_hochberg(conformal_pvalues(s_cal, wrong_cal, s_test), q)


def donor_weights(donor_cal):
    donor_cal = np.asarray(donor_cal)
    _, inv, cnt = np.unique(donor_cal, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]


def select_donor_weighted(s_cal, wrong_cal, s_test, donor_cal, q):
    p = conformal_pvalues(s_cal, wrong_cal, s_test, w_cal=donor_weights(donor_cal))
    return benjamini_hochberg(p, q)


def select_per_class(s_cal, wrong_cal, pred_cal, s_test, pred_test, q, min_cal=20):
    """BH within each predicted class; classes with < min_cal calibration cells
    are never accepted automatically (sent to review)."""
    acc = np.zeros(len(s_test), bool)
    for k in np.unique(pred_test):
        mt, mc = pred_test == k, pred_cal == k
        if mc.sum() < min_cal:
            continue
        acc[mt] = select_cell_level(s_cal[mc], wrong_cal[mc], s_test[mt], q)
    return acc


def select_per_class_global(s_cal, wrong_cal, pred_cal, s_test, pred_test, q, min_cal=20):
    """Class-specific (Mondrian) p-values, then ONE BH over all test cells:
    targets the overall FDR while each cell is compared only with calibration
    cells of its own predicted class."""
    p = np.ones(len(s_test))
    for k in np.unique(pred_test):
        mt, mc = pred_test == k, pred_cal == k
        if mc.sum() >= min_cal:
            p[mt] = conformal_pvalues(s_cal[mc], wrong_cal[mc], s_test[mt])
    return benjamini_hochberg(p, q)


def select_msp(s_test, t=0.90):
    return np.asarray(s_test) >= t


# ---------------------------------------------------------------- metrics
def summarise(accepted, wrong_test, pred_test=None):
    """FDR among accepted labels and certified throughput (fraction accepted)."""
    accepted = np.asarray(accepted, bool); wrong_test = np.asarray(wrong_test, bool)
    n_acc = accepted.sum()
    out = dict(throughput=accepted.mean(),
               fdp=(wrong_test & accepted).sum() / max(n_acc, 1),
               n_review=int((~accepted).sum()))
    if pred_test is not None:
        out["worst_class_fdp"] = max(
            ((wrong_test & accepted & (pred_test == k)).sum() /
             max((accepted & (pred_test == k)).sum(), 1)) for k in np.unique(pred_test))
    return out


# ------------------------------------------------------------- simulation
def _simulate(rng, n_donors, K=8, shift=0.0, donor_sd=0.5, mean_cells=400):
    """Toy annotation problem with donors of unequal size.
    In a shifted domain (shift > 0) a fraction of cells is confidently
    mislabelled as a related class (think CD4 vs CD8 T cells after a disease
    or technology shift): confidence stays high while the label is wrong, which
    is what breaks a fixed MSP cut-off. Donor random effects correlate cells of
    one donor."""
    rows = []
    prior = np.linspace(2, 0.2, K); prior /= prior.sum()        # imbalanced, rare classes
    for d in range(n_donors):
        n = max(50, int(rng.gamma(4, mean_cells / 4)))
        b = rng.normal(0, donor_sd)                              # donor effect on difficulty
        y = rng.choice(K, n, p=prior)
        logits = rng.normal(0, 1, (n, K))
        target = y.copy()
        flip = rng.random(n) < 0.06 * shift * np.exp(b)          # confident errors, donor-dependent
        target[flip] = (y[flip] + 1) % K                         # neighbouring class
        margin = rng.gamma(2.0, 1.5, n) + 1.0 - b
        logits[np.arange(n), target] += margin
        p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        rows.append((np.full(n, d), y, p.argmax(1), p.max(1)))
    return tuple(np.concatenate(z) for z in zip(*rows))


def demo(n_rep=500, q=0.05, n_target_cal_donors=3, seed=0):
    rng = np.random.default_rng(seed)
    names = ("MSP >= 0.90", "conformal, SOURCE calibration", "conformal, target cell-level",
             "conformal, target donor-weighted", "conformal, target per-class BH",
             "conformal, target per-class p, global BH")
    res = {k: [] for k in names}
    for _ in range(n_rep):
        ds, ys, ps, ss = _simulate(rng, n_donors=6, shift=0.0)          # source (reference atlas)
        dt, yt, pt, st = _simulate(rng, n_donors=3 + n_target_cal_donors, shift=1.0)  # target
        cal = dt < n_target_cal_donors; te = ~cal
        ws, wt = ps != ys, pt != yt
        acc = {names[0]: select_msp(st[te]),
               names[1]: select_cell_level(ss, ws, st[te], q),
               names[2]: select_cell_level(st[cal], wt[cal], st[te], q),
               names[3]: select_donor_weighted(st[cal], wt[cal], st[te], dt[cal], q),
               names[4]: select_per_class(st[cal], wt[cal], pt[cal], st[te], pt[te], q),
               names[5]: select_per_class_global(st[cal], wt[cal], pt[cal], st[te], pt[te], q)}
        for k, a in acc.items():
            res[k].append(summarise(a, wt[te], pt[te]))
    print(f"target FDR q = {q}; {n_rep} simulated deployments; "
          f"{n_target_cal_donors} labelled target donors; 3 unseen test donors\n")
    print(f"{'procedure':42s} {'FDR (mean +/- 2SE)':>20s} {'throughput':>11s} {'worst-class FDP':>16s}")
    for k, v in res.items():
        f = np.array([r["fdp"] for r in v]); t = np.array([r["throughput"] for r in v])
        w = np.array([r["worst_class_fdp"] for r in v])
        se = f.std(ddof=1) / np.sqrt(len(f))
        print(f"{k:42s} {f.mean():9.3f} +/- {2*se:.3f}   {t.mean():11.3f} {w.mean():16.3f}")


if __name__ == "__main__":
    import sys
    demo(n_target_cal_donors=int(sys.argv[1]) if len(sys.argv) > 1 else 3)
