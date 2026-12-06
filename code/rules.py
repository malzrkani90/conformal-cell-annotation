"""Selection rules for the v3 re-analysis (pre-specified on simulation only)."""
import numpy as np
from conformal_selection import (conformal_pvalues, benjamini_hochberg, select_cell_level,
                                 select_per_class_global)
from clustered_selection import select_clustered

MIN_CAL = 20


def frac_calibratable(pred_cal, pred_test, min_cal=MIN_CAL):
    """Fraction of test cells whose predicted class has >= min_cal calibration cells.
    Uses only calibration labels-free counts and test predictions (no test labels)."""
    cls, cnt = np.unique(pred_cal, return_counts=True)
    ok = set(cls[cnt >= min_cal])
    return np.mean([p in ok for p in pred_test]) if len(pred_test) else 0.0


def select_adaptive(s_cal, w_cal, p_cal, s_te, p_te, q, tau, per_cluster, seed):
    """Class-specific if at least tau of test cells are calibratable, else clustered."""
    if frac_calibratable(p_cal, p_te) >= tau:
        return select_per_class_global(s_cal, w_cal, p_cal, s_te, p_te, q), "class-specific"
    return select_clustered(s_cal, w_cal, p_cal, s_te, p_te, q, seed=seed,
                            per_cluster=per_cluster), "clustered"
