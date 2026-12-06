# Automatic cell-type annotation under disease shift: conformal selection with limited target labels

Code, cached probe outputs and results for the manuscript *"Automatic cell-type annotation under disease shift: an empirical
evaluation of conformal selection with limited target labels"*.

All data come from the CZ CELLxGENE Census, release **2025-01-30** (expression and the hosted
scVI, Geneformer, TranscriptFormer TF-Sapiens and TF-Exemplar embeddings). Nothing here needs a GPU.

## Layout

| Folder | Contents |
|---|---|
| `code/` | All scripts (see the pipeline below) |
| `results/scores/` | Cached probe outputs: confidence score, predicted label and error indicator for every cell and representation (`v2_<atlas>_scores.npz` for the four development atlases, `ext_<cohort>_scores.npz` for the two external cohorts) and probe accuracies |
| `results/development/` | Every draw (`v4_all_draws.csv.gz`), per-setting summaries with 95% intervals and verdicts (`v4_overview.csv`, `v4_atlas.csv`), and the simulation used to fix the clustering rule (`dev_sim_summary.csv`) |
| `results/external/` | External-validation summaries (SEA-AD MTG and rheumatoid arthritis) |
| `results/full_scale/` | Same pipeline on every cell of each cohort (added when the full-scale run finishes) |
| `results/tradeoff/` | Realised FDR and throughput at eight nominal levels for every procedure, and throughput at a matched realised FDR of 0.05 |
| `figures/` | Figures 1-5 (PDF, vector, and 600 dpi PNG) |
| `supplementary/` | Supplementary Tables S1-S4 |

## Pipeline

```bash
pip install -r requirements.txt
cd code

# 1. Probe outputs from the Census (about 15-20 min per cohort at 300 cells per donor)
python3 pilot_fm_v3.py --dataset kidney --reps 0 --out ../results/scores/v2_kidney.csv
#    every cell, streamed in chunks (memory stays below ~6 GB):
python3 pilot_fm_full.py --dataset kidney --out ../results/full_scale/full_kidney.csv

# 2. Clustering rule fixed on simulated data only (never on the atlases)
python3 dev_sim.py                      # -> dev_sim_summary.csv, dev_choice.txt

# 3. 500 random draws of k labelled diseased donors, all procedures, from the cached scores
python3 reanalysis_v3.py --dir ../results/scores --prefix v2 --datasets kidney,lupus,covid,hlca \
    --draws 500 --per-cluster 100 --tau 0.9 --min-cal 100 --out v4_draws.csv
python3 reanalysis_v3.py --dir ../results/scores --prefix ext --datasets sead,ra \
    --draws 500 --per-cluster 100 --tau 0.9 --min-cal 100 --out ext_draws.csv

# 4. Error/throughput trade-off curves (8 nominal levels, 100 draws) and Figure 5
python3 tradeoff.py --dir ../results/scores --prefix v2 --datasets kidney,lupus,covid,hlca --draws 100 --out tradeoff_dev.csv.gz
python3 tradeoff.py --dir ../results/scores --prefix ext --datasets sead,ra --draws 100 --out tradeoff_ext.csv.gz
python3 make_fig_tradeoff.py tradeoff_dev.csv.gz tradeoff_ext.csv.gz ../figures

# 5. Summaries with intervals and verdicts, then figures
python3 summarise_v3.py v4_draws.csv ../results/development
python3 make_figs_v4.py <settings.csv> <draws.csv> ../figures
```

`external_protocol.txt` was written and frozen before the two external cohorts were downloaded.

## Random seeds

* Donor split (70/30 of healthy donors), cell subsampling and the probe-training subset: seed 0.
* Draw r of k calibration donors: `numpy.random.default_rng([1, rep_index, k, cohort_index])` in
  `reanalysis_v3.py`, `[7, rep_index, k, cohort_index]` in `tradeoff.py`; the clustering seed of each draw
  comes from the same stream. Representation and cohort indices are the orders of `REPS` and `DSIDX`.
* Simulation: seeds are set inside `dev_sim.py`.

## Verdicts

`zero acceptance` (no cell accepted in any draw), `minimal acceptance` (mean throughput < 0.5%, some cells
accepted), `exceeds` (lower 95% limit > q), `within q` (FDR + 1.645 SE <= q), `near q` (otherwise).

## Notes

* **Uncertainty.** FDR is the mean false discovery proportion over B = 500 draws; SE = sd / sqrt(B);
  two-sided 95% interval = FDR +/- 1.96 SE; "within q" requires the one-sided bound FDR + 1.645 SE <= q.
  The 500 draws re-use the same donors, so they are not 500 independent cohorts.
* **Geneformer.** The hosted Geneformer model was fine-tuned on Census cell-type labels, so its
  results are an optimistic upper bound; every conclusion holds with it removed.
* **scVI.** The hosted scVI model was trained on Census cells without labels (transductive).

## Licence and citation

Code: MIT. Data: CZ CELLxGENE Census terms (CC BY 4.0 for the datasets used).
Please cite the manuscript when using this code.
