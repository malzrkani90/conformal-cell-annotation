#!/usr/bin/env python3
"""
pilot_fm.py -- Aim A pilot across representations, including foundation models.

For one CELLxGENE Census dataset (release 2025-01-30) it builds:
  PCA-50 (HVGs fitted on reference training donors) and four hosted embeddings
  from the Census contrib bucket: scVI, Geneformer (Census fine-tuned),
  TranscriptFormer TF-Sapiens and TF-Exemplar.
Deployment: reference = healthy donors -> target = diseased donors.
A logistic-regression probe is trained on healthy training donors; then, at
FDR q, automatic acceptance is compared: MSP >= 0.90, conformal selection
calibrated on held-out healthy donors, and conformal selection calibrated on k
labelled diseased donors (cell-level and class-specific p-values + global BH).

Caveats recorded in the output: the hosted scVI model was trained on Census
cells without labels (transductive); the hosted Geneformer was fine-tuned on
Census cell-type labels, so its results are an optimistic upper bound.

    python3 pilot_fm.py --dataset kidney --out results_kidney.csv
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal_selection import (select_msp, select_cell_level, select_per_class_global, summarise)
from clustered_selection import select_clustered, select_per_class_fallback

DATASETS = {"kidney": "dea717d4-7bc0-4e46-950f-fd7e1cc8df7d",
            "lupus": "218acb0f-9f2f-4f76-b90b-15a4b7c7f629",
            "covid": "c7775e88-49bf-4ba2-a03b-93f00447c958",
            "hlca": "9f222629-9e39-47d0-b83f-e08d610c7479",
            # external validation cohorts, frozen protocol (external_protocol.txt), never used in development
            "sead": "c2876b1b-06d8-4d96-a56b-5304f815b99a",   # SEA-AD MTG whole taxonomy, dementia vs normal, nuclei
            "ra": "d18736c3-6292-4379-919a-d6d973204c87"}     # rheumatoid arthritis vs normal
VERSION = "2025-01-30"
EMB = {"scVI": "CxG-czi-10", "Geneformer (fine-tuned)": "CxG-czi-11",
       "TF-Sapiens": "CxG-czi-12", "TF-Exemplar": "CxG-czi-13"}
CFG = {"vfs.s3.region": "us-west-2", "vfs.s3.no_sign_request": "true",
       "vfs.s3.ca_file": os.environ.get("SSL_CERT_FILE", "/root/.ccr/ca-bundle.crt")}


def read_embedding(name, joinids, ctx):
    import tiledbsoma
    uri = f"s3://cellxgene-contrib-public/contrib/cell-census/soma/{VERSION}/{EMB[name]}"
    with tiledbsoma.open(uri, context=ctx) as A:
        d = A.shape[1]
        t = A.read(coords=(joinids,)).tables().concat().to_pandas()
    pos = pd.Series(np.arange(len(joinids)), index=joinids)
    E = np.zeros((len(joinids), d), np.float32)
    E[pos[t.soma_dim_0.values].values, t.soma_dim_1.values] = t.soma_data.values
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--cells-per-donor", type=int, default=300)
    ap.add_argument("--max-train", type=int, default=25000)
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--ks", default="1,3,10"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cellxgene_census, tiledbsoma, scanpy as sc
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    t0 = time.time(); rng = np.random.default_rng(0)
    ctx = cellxgene_census.get_default_soma_context(tiledb_config=CFG)
    census = cellxgene_census.open_soma(uri=f"s3://cellxgene-census-public-us-west-2/cell-census/{VERSION}/soma/", context=ctx)
    exp = census["census_data"]["homo_sapiens"]
    obs = exp.obs.read(value_filter=f"dataset_id == '{DATASETS[a.dataset]}'",
                       column_names=["soma_joinid", "donor_id", "disease", "cell_type"]).concat().to_pandas()
    for c in ("donor_id", "disease", "cell_type"):
        obs[c] = obs[c].astype(str)
    obs = obs.groupby("donor_id", group_keys=False).apply(
        lambda g: g.sample(min(len(g), a.cells_per_donor), random_state=0)).sort_values("soma_joinid")
    jid = obs.soma_joinid.values
    donor, disease, label = obs.donor_id.values, obs.disease.values, obs.cell_type.values
    healthy = np.unique(donor[disease == "normal"]); target = np.unique(donor[disease != "normal"])
    print(f"[{a.dataset}] {len(obs)} cells, {len(healthy)} healthy, {len(target)} diseased donors, "
          f"{len(np.unique(label))} types ({time.time()-t0:.0f}s)", flush=True)

    hp = rng.permutation(healthy); n_tr = int(0.7 * len(hp))
    tr, src_cal = np.isin(donor, hp[:n_tr]), np.isin(donor, hp[n_tr:])
    tr_idx = np.nonzero(tr)[0]
    if len(tr_idx) > a.max_train:
        tr_fit = np.zeros(len(obs), bool); tr_fit[rng.choice(tr_idx, a.max_train, replace=False)] = True
    else:
        tr_fit = tr

    reps = {}
    X = cellxgene_census.get_anndata(census, "Homo sapiens", obs_coords=jid, column_names={"obs": ["soma_joinid"]})
    X = X[pd.Series(np.arange(X.n_obs), index=X.obs.soma_joinid.values)[jid].values].copy()
    sc.pp.normalize_total(X, target_sum=1e4); sc.pp.log1p(X)
    sub = X[tr].copy(); sc.pp.highly_variable_genes(sub, n_top_genes=2000, flavor="seurat")
    G = X[:, sub.var_names[sub.var.highly_variable.values]].X
    G = G.toarray() if hasattr(G, "toarray") else np.asarray(G); del X, sub
    Gs = np.clip(StandardScaler().fit(G[tr]).transform(G), -10, 10)
    reps["PCA-50"] = PCA(50, random_state=0).fit(Gs[tr]).transform(Gs); del G, Gs
    print(f"  PCA done ({time.time()-t0:.0f}s)", flush=True)
    for name in EMB:
        reps[name] = read_embedding(name, jid, ctx)
        print(f"  {name}: {reps[name].shape} ({time.time()-t0:.0f}s)", flush=True)

    rows, accs, cache = [], [], {}
    ks = [int(k) for k in a.ks.split(",") if int(k) < len(target)]
    for rname, Z in reps.items():
        Z = StandardScaler().fit(Z[tr]).transform(Z)
        clf = LogisticRegression(C=0.1, max_iter=2000).fit(Z[tr_fit], label[tr_fit])
        P = clf.predict_proba(Z); pred = clf.classes_[P.argmax(1)]; s = P.max(1); wrong = pred != label
        tgt = np.isin(donor, target)
        cache[rname] = dict(s=s, wrong=wrong, pred=pred)
        accs.append(dict(dataset=a.dataset, rep=rname, acc_healthy_heldout=1 - wrong[src_cal].mean(),
                         acc_disease=1 - wrong[tgt].mean()))
        rr = np.random.default_rng(1)
        for k in ks:
            for r in range(a.reps):
                tp = rr.permutation(target); cal, te = np.isin(donor, tp[:k]), np.isin(donor, tp[k:])
                sel = {"conformal, target cell-level": select_cell_level(s[cal], wrong[cal], s[te], a.q),
                       "conformal, target class-specific": select_per_class_global(
                           s[cal], wrong[cal], pred[cal], s[te], pred[te], a.q),
                       "conformal, target class-specific + fallback": select_per_class_fallback(
                           s[cal], wrong[cal], pred[cal], s[te], pred[te], a.q)}
                for pc in (200, 400):
                    sel[f"conformal, target clustered ({pc}/cluster)"] = select_clustered(
                        s[cal], wrong[cal], pred[cal], s[te], pred[te], a.q, seed=1000 * k + r, per_cluster=pc)
                for m, acc in sel.items():
                    rows.append(dict(dataset=a.dataset, rep=rname, k=k, r=r, method=m,
                                     **summarise(acc, wrong[te], pred[te])))
        print(f"  {rname}: acc healthy {accs[-1]['acc_healthy_heldout']:.3f}, disease {accs[-1]['acc_disease']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    np.savez_compressed(a.out.replace(".csv", "_scores.npz"), donor=donor, disease=disease, label=label,
                        healthy=healthy, target=target, src_cal=src_cal,
                        **{f"{rn}|{key}": v for rn, d in cache.items() for key, v in d.items()})
    pd.DataFrame(accs).to_csv(a.out.replace(".csv", "_accuracy.csv"), index=False)
    print(df.groupby(["rep", "k", "method"]).agg(FDR=("fdp", "mean"), throughput=("throughput", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
