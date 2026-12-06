#!/usr/bin/env python3
"""
pilot_kidney.py -- first real-data pilot for Aim A (certified automatic annotation).

Data: KPMP/HuBMAP "An atlas of healthy and injured cell states and niches in the
human kidney" v1.5, single-cell RNA-seq (CELLxGENE Census 2025-11-10,
dataset_id dea717d4-7bc0-4e46-950f-fd7e1cc8df7d; 225,177 cells, 77 donors:
26 healthy, 37 CKD, 14 AKI; author cell-type labels).

Deployment simulated:  reference = healthy donors  ->  target = CKD + AKI donors.
  * representation : 2,000 HVGs + PCA-50 fitted on healthy training donors only
  * classifier     : multinomial logistic regression on healthy training donors
  * source calibration: held-out healthy donors (what a user has by default)
  * target calibration: k labelled CKD/AKI donors (k = 1, 2, 3, 5, 10)
  * test           : the remaining CKD/AKI donors (never used for anything else)
Procedures compared at FDR q = 0.05: MSP >= 0.90, conformal selection with
source calibration, and with target calibration (cell-level, donor-weighted,
class-specific p-values + global BH).

    python3 pilot_kidney.py kidney_sc.h5ad --out pilot_results.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal_selection import (select_msp, select_cell_level, select_donor_weighted,
                                 select_per_class_global, summarise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5ad"); ap.add_argument("--out", default="pilot_results.csv")
    ap.add_argument("--cells-per-donor", type=int, default=600)
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--q", type=float, default=0.05)
    a = ap.parse_args()
    import anndata as ad, scanpy as sc
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    A = ad.read_h5ad(a.h5ad, backed="r")
    obs = A.obs[["donor_id", "disease", "cell_type"]].astype(str)
    keep = np.concatenate([rng.permutation(np.nonzero(obs.donor_id.values == d)[0])[:a.cells_per_donor]
                           for d in obs.donor_id.unique()])
    keep.sort()
    X = A[keep].to_memory()
    X.obs = X.obs[["donor_id", "disease", "cell_type"]].astype(str)
    sc.pp.normalize_total(X, target_sum=1e4); sc.pp.log1p(X)
    donor, disease, label = X.obs.donor_id.values, X.obs.disease.values, X.obs.cell_type.values
    healthy = np.unique(donor[disease == "normal"]); target = np.unique(donor[disease != "normal"])
    print(f"{X.n_obs} cells, {len(healthy)} healthy donors, {len(target)} disease donors", flush=True)

    # fixed split of healthy donors: 70% train, 30% source calibration
    hp = rng.permutation(healthy); n_tr = int(0.7 * len(hp))
    tr, src_cal = np.isin(donor, hp[:n_tr]), np.isin(donor, hp[n_tr:])
    sub = X[tr].copy()
    sc.pp.highly_variable_genes(sub, n_top_genes=2000, flavor="seurat")
    g = sub.var_names[sub.var.highly_variable.values]
    G = X[:, g].X; G = G.toarray() if hasattr(G, "toarray") else np.asarray(G)
    s1 = StandardScaler().fit(G[tr]); Gs = np.clip(s1.transform(G), -10, 10)
    Z = PCA(50, random_state=0).fit(Gs[tr]).transform(Gs)
    Z = StandardScaler().fit(Z[tr]).transform(Z)
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(Z[tr], label[tr])
    P = clf.predict_proba(Z); pred = clf.classes_[P.argmax(1)]; s = P.max(1)
    wrong = pred != label
    print(f"accuracy: healthy held-out {1 - wrong[src_cal].mean():.3f}, "
          f"disease donors {1 - wrong[np.isin(donor, target)].mean():.3f}", flush=True)

    rows = []
    for k in (1, 2, 3, 5, 10):
        for r in range(a.reps):
            tp = rng.permutation(target)
            cal, te = np.isin(donor, tp[:k]), np.isin(donor, tp[k:])
            acc = {"MSP >= 0.90": select_msp(s[te]),
                   "conformal, source calibration": select_cell_level(s[src_cal], wrong[src_cal], s[te], a.q),
                   "conformal, target cell-level": select_cell_level(s[cal], wrong[cal], s[te], a.q),
                   "conformal, target donor-weighted": select_donor_weighted(s[cal], wrong[cal], s[te], donor[cal], a.q),
                   "conformal, target class-specific": select_per_class_global(s[cal], wrong[cal], pred[cal], s[te], pred[te], a.q)}
            for m, sel in acc.items():
                rows.append(dict(k_target_donors=k, rep=r, method=m, **summarise(sel, wrong[te], pred[te])))
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    summ = df.groupby(["k_target_donors", "method"]).agg(FDR=("fdp", "mean"), FDR_sd=("fdp", "std"),
                                                         throughput=("throughput", "mean")).round(3)
    print(summ.to_string())


if __name__ == "__main__":
    main()
