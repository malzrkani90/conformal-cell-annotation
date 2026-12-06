#!/usr/bin/env python3
"""
pilot_fm_full.py -- full-scale (every cell) version of pilot_fm_v3.py.

Same design as the subsampled runs (healthy donors -> diseased donors, 70/30 split
of healthy donors with the same seed, logistic-regression probe on <= 25,000
training cells), but every cell of the dataset is scored. Cells are streamed from
the CZ CELLxGENE Census (release 2025-01-30) in chunks, so memory stays bounded.

Differences from the subsampled script (all forced by memory, none by results):
  * HVG selection, the StandardScaler and PCA are fitted on the probe-training
    subset (<= 25,000 healthy training cells) instead of on all training cells.
  * Predicted and true labels are stored as integer codes (classes in `classes`).
Output: <out>_scores.npz in the format read by reanalysis_v3.py, and <out>_accuracy.csv.

    python3 pilot_fm_full.py --dataset kidney --out full/full_kidney.csv
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

DATASETS = {"kidney": "dea717d4-7bc0-4e46-950f-fd7e1cc8df7d",
            "lupus": "218acb0f-9f2f-4f76-b90b-15a4b7c7f629",
            "covid": "c7775e88-49bf-4ba2-a03b-93f00447c958",
            "hlca": "9f222629-9e39-47d0-b83f-e08d610c7479",
            "sead": "c2876b1b-06d8-4d96-a56b-5304f815b99a",
            "ra": "d18736c3-6292-4379-919a-d6d973204c87"}
VERSION = "2025-01-30"
EMB = {"scVI": "CxG-czi-10", "Geneformer (fine-tuned)": "CxG-czi-11",
       "TF-Sapiens": "CxG-czi-12", "TF-Exemplar": "CxG-czi-13"}
CFG = {"vfs.s3.region": "us-west-2", "vfs.s3.no_sign_request": "true",
       "vfs.s3.ca_file": os.environ.get("SSL_CERT_FILE", "/root/.ccr/ca-bundle.crt")}


def read_embedding(A, joinids):
    t = A.read(coords=(joinids,)).tables().concat().to_pandas()
    pos = pd.Series(np.arange(len(joinids)), index=joinids)
    E = np.zeros((len(joinids), A.shape[1]), np.float32)
    E[pos[t.soma_dim_0.values].values, t.soma_dim_1.values] = t.soma_data.values
    return E


def read_expr(census, joinids, genes=None):
    import cellxgene_census, scanpy as sc
    X = cellxgene_census.get_anndata(census, "Homo sapiens", obs_coords=joinids,
                                     column_names={"obs": ["soma_joinid"]})
    X = X[pd.Series(np.arange(X.n_obs), index=X.obs.soma_joinid.values)[joinids].values].copy()
    sc.pp.normalize_total(X, target_sum=1e4); sc.pp.log1p(X)
    if genes is None:
        return X
    G = X[:, genes].X
    return G.toarray() if hasattr(G, "toarray") else np.asarray(G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--max-train", type=int, default=25000)
    ap.add_argument("--chunk", type=int, default=40000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cellxgene_census, tiledbsoma, scanpy as sc
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    t0 = time.time(); rng = np.random.default_rng(0)
    ctx = cellxgene_census.get_default_soma_context(tiledb_config=CFG)
    census = cellxgene_census.open_soma(uri=f"s3://cellxgene-census-public-us-west-2/cell-census/{VERSION}/soma/", context=ctx)
    obs = census["census_data"]["homo_sapiens"].obs.read(
        value_filter=f"dataset_id == '{DATASETS[a.dataset]}'",
        column_names=["soma_joinid", "donor_id", "disease", "cell_type"]).concat().to_pandas()
    for c in ("donor_id", "disease", "cell_type"):
        obs[c] = obs[c].astype(str)
    obs = obs.sort_values("soma_joinid").reset_index(drop=True)
    jid = obs.soma_joinid.values
    donor, disease, label = obs.donor_id.values, obs.disease.values, obs.cell_type.values
    healthy = np.unique(donor[disease == "normal"]); target = np.unique(donor[disease != "normal"])
    n = len(obs)
    print(f"[{a.dataset}] {n} cells (all), {len(healthy)} healthy, {len(target)} diseased donors, "
          f"{len(np.unique(label))} types ({time.time()-t0:.0f}s)", flush=True)

    hp = rng.permutation(healthy); n_tr = int(0.7 * len(hp))
    tr, src_cal = np.isin(donor, hp[:n_tr]), np.isin(donor, hp[n_tr:])
    tr_idx = np.nonzero(tr)[0]
    fit_idx = np.sort(rng.choice(tr_idx, a.max_train, replace=False)) if len(tr_idx) > a.max_train else tr_idx
    classes, ycode = np.unique(label, return_inverse=True)
    y_fit = label[fit_idx]

    # ---- fit every probe on the training subset only
    models = {}
    X = read_expr(census, jid[fit_idx])
    sc.pp.highly_variable_genes(X, n_top_genes=2000, flavor="seurat")
    genes = X.var_names[X.var.highly_variable.values]
    G = X[:, genes].X; G = G.toarray() if hasattr(G, "toarray") else np.asarray(G); del X
    sc1 = StandardScaler().fit(G); pca = PCA(50, random_state=0).fit(np.clip(sc1.transform(G), -10, 10))
    Z = pca.transform(np.clip(sc1.transform(G), -10, 10)); del G
    sc2 = StandardScaler().fit(Z)
    models["PCA-50"] = (sc2, LogisticRegression(C=0.1, max_iter=2000).fit(sc2.transform(Z), y_fit))
    print(f"  PCA probe fitted ({time.time()-t0:.0f}s)", flush=True)
    arrays = {}
    for name, e in EMB.items():
        arrays[name] = tiledbsoma.open(f"s3://cellxgene-contrib-public/contrib/cell-census/soma/{VERSION}/{e}", context=ctx)
        Z = read_embedding(arrays[name], jid[fit_idx]); s_ = StandardScaler().fit(Z)
        models[name] = (s_, LogisticRegression(C=0.1, max_iter=2000).fit(s_.transform(Z), y_fit))
        print(f"  {name} probe fitted ({time.time()-t0:.0f}s)", flush=True)

    # ---- score every cell, streamed
    cidx = {r: np.searchsorted(classes, m[1].classes_) for r, m in models.items()}
    S = {r: np.zeros(n, np.float32) for r in models}; PR = {r: np.zeros(n, np.int32) for r in models}
    for st in range(0, n, a.chunk):
        j = jid[st:st + a.chunk]
        G = read_expr(census, j, genes)
        Zs = {"PCA-50": pca.transform(np.clip(sc1.transform(G), -10, 10))}; del G
        for name in EMB:
            Zs[name] = read_embedding(arrays[name], j)
        for r, (scl, clf) in models.items():
            P = clf.predict_proba(scl.transform(Zs[r]))
            S[r][st:st + len(j)] = P.max(1); PR[r][st:st + len(j)] = cidx[r][P.argmax(1)]
        del Zs
        print(f"  scored {min(st + a.chunk, n)}/{n} ({time.time()-t0:.0f}s)", flush=True)

    tgt = np.isin(donor, target); accs, out = [], {}
    for r in models:
        wrong = PR[r] != ycode
        out.update({f"{r}|s": S[r], f"{r}|wrong": wrong, f"{r}|pred": PR[r]})
        accs.append(dict(dataset=a.dataset, rep=r, n_cells=n, acc_healthy_heldout=1 - wrong[src_cal].mean(),
                         acc_disease=1 - wrong[tgt].mean()))
        print(f"  {r}: acc healthy {accs[-1]['acc_healthy_heldout']:.3f}, disease {accs[-1]['acc_disease']:.3f}", flush=True)
    np.savez_compressed(a.out.replace(".csv", "_scores.npz"), donor=donor, disease=disease, label=ycode,
                        classes=classes, healthy=healthy, target=target, src_cal=src_cal, **out)
    pd.DataFrame(accs).to_csv(a.out.replace(".csv", "_accuracy.csv"), index=False)
    print(f"done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
