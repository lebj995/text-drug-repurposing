# Zero-shot drug repurposing on a restricted PrimeKG with text

Code for a thesis on zero-shot drug repurposing: ranking diseases for a drug when the test diseases have no known drug in the training graph, using a relational encoder (CompGCN-style) with a DistMult decoder, SapBERT disease text, and a nearest-neighbour (kNN) score on the text.

Code comments, notebook text and printed messages are in Italian.

## What is not included

- **Data.** No data, embeddings or checkpoints are in this repository.
- **The first preparation step.** The pipeline starts from files prepared earlier: `graph_data.pt`, the disease text table (`primekg_mondo_disease_dataset.csv`), the id maps, the SapBERT embeddings and the original split (fold 0). The code that created them is not included, so the pipeline cannot be run from raw PrimeKG alone.
- **MONDO release.** The MONDO release used for the disease texts was not recorded.
- **Some training notebooks.** See [Known gaps](#known-gaps).

## Data

PrimeKG: Harvard Dataverse, [doi:10.7910/DVN/IXA7BM](https://doi.org/10.7910/DVN/IXA7BM). The scripts read `kg.csv` and `drug_features.tab` from `~/tesi/data/`.

## Requirements

Python 3.11, PyTorch 2.5.1, PyTorch Geometric 2.6.1, geoopt 0.5.1, transformers 4.49.0. See `requirements.txt`. The launchers also need `jupyter nbconvert`. Training needs a CUDA GPU.

`txgnn_benchmark/prep_txgnn.py` and `run_fold.py` need the [TxGNN](https://github.com/mims-harvard/TxGNN) package and DGL, in a separate environment (Python 3.8 and PyTorch 1.8.1 were used).

## Paths

Most files use the fixed working folder `~/tesi`, and the launchers look for the notebooks directly inside it. To run the code, copy the files you need into `~/tesi` (without the subfolders).

Some files read two environment variables. Leave them at their defaults unless you also change the fixed `~/tesi` paths in the other files.

| Variable | Default | Content |
|---|---|---|
| `DATA_DIR` | `~/tesi` | data, folds, checkpoints and scores |
| `TXGNN_DIR` | `~/txgnn_work` | TxGNN inputs and outputs |

## Models and seeds

| Name | Model |
|---|---|
| E1 | relational encoder + DistMult, no text |
| E3 | E1 with SapBERT disease text as input |
| E3D | E3 with drug text as well |
| T3 | hyperbolic variant of E3 (tangent-space LayerNorm, Euclidean decoder) |
| U3 | flat (Euclidean) twin of T3 |
| V1, V2, V3 | training episodes made closer to low-degree diseases: weighted sampling, stronger edge masking, loss weighting |

| Seed block | Seeds |
|---|---|
| S01 | 0-1 |
| S34 | 3-4 |
| S56 | 5-6 |

The drug-text experiment uses seeds 5-6 and a replication with seeds 7-8.

## Pipeline

In the names below, `fold*` means folds 0-4 unless stated otherwise.

**1. Data and folds** (`data_prep/`)

1. `BUILD_CV.py`: builds folds 1-4 from the prepared files (fold 0 is the original split).
2. `CALCOLA_VARIANTI_TESTO.py`: SapBERT embeddings of the disease text variants.
3. `COSTRUISCI_TESTO_FARMACI.py`: SapBERT embeddings of the drug text.
4. `COSTRUISCI_GRAFO_ESTESO.py`, `COSTRUISCI_ARCHI_TESTO.py`: extended graph, and graph with text-based disease-disease edges.

**2. Training** (`training/`)

1. E1, E3: `tesi_server.ipynb` (fold 0, seeds 0-4), `tesi_cv_fold1-4.ipynb` (seeds 0-2, plus T3 and U3 seeds 0-1), `tesi_e1new_fold1-4.ipynb` (E1, seeds 3-4).
2. E3 seeds 2-4 and text variants: `tesi_conf_fold*.ipynb`.
3. T3, U3 on fold 0: `tesi_hypT_gpu*.ipynb`, `tesi_hypT2_gpu*.ipynb`, `tesi_u3_gpu*.ipynb`.
4. Episodes: `tesi_epi_*` (S34), `tesi_epi2_*` (S56, with the uniform-episode baseline), `tesi_epi3_*` (masking dose for V2), run by `lancia_epi.py`, `lancia_epi2.py`, `lancia_epi3.py`.
5. Drug text: `tesi_epi4_*`, `tesi_epi5_*`, run by `lancia_epi4.py`, `lancia_epi5.py`, `catena_epi45.sh`.
6. Baselines (DistMult, TransE, R-GCN): `tesi_base_*`, run by `lancia_base.py`.
7. Other experiments: `tesi_seed5_9_gpu*` (more seeds on fold 0), `tesi_hypK_*`, `tesi_hypR_*`, `tesi_hypS_*` (hyperbolic pilots), `tesi_d32_gpu*` (dimension 32), `tesi_res_*` with `lancia_fold4.sh` (initial residual), `tesi_fullgraph.ipynb` and `tesi_fg_cap8000_*` (extended graph), `tesi_txt_*` (text edges).

**3. Evaluation** (`evaluation/`)

1. Per-row scores: `tesi_cvscore_fold*` (S01), `tesi_lam2_fold*` (S34), `tesi_lam_fold*` (kNN weight by degree band, read by `ANALISI_BANDE_LAMBDA.py`), `tesi_knn_varianti(1).ipynb` (kNN variants, read by `ANALISI_KNN_VARIANTI.py`), `tesi_knn_fold*` (kNN only), `tesi_ens_fold*` (E3 + R-GCN), `tesi_fewshot_fold*` (few-shot), `tesi_res_score_fold2.ipynb`.
2. Restricted candidate list: `tesi_rist_*`, `tesi_rist2_*`, `tesi_rist3_*`, `tesi_rist4_*`, checked by `VERIFICA_RIST4.py`.
3. The notebooks for kNN, ensemble, few-shot and restricted lists are run by the matching `lancia_*.py`.

**4. Tables and analyses** (`evaluation/`): `TABELLE_CAP5.py`, `TABELLA_RIST*.py`, `ANALISI_*.py`, `CONTROLLO_*.py`, `iperbolico_deg10.py`, `tesi_cv_analisi.ipynb`, `tesi_res_analisi.ipynb`.

**5. Figure** (`figures/`): `disease_degree.py`, which uses the helper module `comune.py` (keep both in the same folder). It writes to `~/tesi/fig_degree/`, which must exist.

**6. Comparison with TxGNN** (`txgnn_benchmark/`), in this order:

1. `prep_txgnn.py`, `run_fold.py`: prepare the inputs and train TxGNN on each fold.
2. `eval_txgnn.py`, `eval_txgnn_cal.py`: score TxGNN.
3. `eval_E1_direzioni.py`, `eval_modelli_direzione_txgnn.py`: score our models in the direction used by TxGNN (ranking drugs for a disease).
4. `confronto_txgnn.py`, `confronto_direzioni.py`, `confronto_direzioni2.py`, `auroc_equivalente.py`: comparisons.

## Script to thesis map

| Topic | Scripts | Thesis |
|---|---|---|
| Degree distribution figure | `disease_degree.py` | Chapter 3 |
| Folds | `BUILD_CV.py` | Chapter 3 |
| Degree unit, duplicated pairs | `CONTROLLO_GRADO.py`, `CONTROLLO_DOPPIO.py` | Chapter 3 |
| E1 and E3 | `tesi_server.ipynb`, `tesi_cv_fold*`, `tesi_e1new_*`, `tesi_conf_*`, `tesi_seed5_9_*`, `tesi_cvscore_*`, `ANALISI_10SEED.py`, `TABELLE_CAP5.py` | Chapter 5 |
| Text variants | `CALCOLA_VARIANTI_TESTO.py` | Chapter 5 |
| Analysis of the five folds | `tesi_cv_analisi.ipynb` | Chapters 5 and 6 |
| kNN and its weight (lambda) | `tesi_knn_*`, `tesi_lam_*`, `tesi_lam2_*`, `ANALISI_KNN_VARIANTI.py`, `ANALISI_BANDE_LAMBDA.py`, `ANALISI_LAMBDA_CONFERMA.py` | Chapter 5 |
| Baselines | `tesi_base_*`, `ANALISI_BASELINE.py` | Chapter 5 |
| Ensemble of E3 with the R-GCN baseline | `tesi_ens_fold*` | Chapter 5 and Appendix on baselines |
| Episodes V1-V3 | `tesi_epi_*`, `tesi_epi2_*`, `tesi_epi3_*`, `ANALISI_EPI*.py`, `ANALISI_V2_LAMBDA.py` | Chapter 5 |
| Restricted candidate list | `tesi_rist*`, `TABELLA_RIST*.py`, `VERIFICA_RIST4.py`, `ANALISI_RIST3.py` | Chapter 5 |
| Few-shot | `tesi_fewshot_*`, `ANALISI_FEWSHOT*.py` | Chapter 5, section on the few-shot setting |
| Drug text | `tesi_epi4_*`, `tesi_epi5_*`, `COSTRUISCI_TESTO_FARMACI.py` | Chapter 5, "what did not work" |
| Extended graph and text edges | `COSTRUISCI_GRAFO_ESTESO.py`, `COSTRUISCI_ARCHI_TESTO.py`, `tesi_fullgraph.ipynb`, `tesi_fg_cap8000_*`, `tesi_txt_*`, `ANALISI_GRAFO_ESTESO.py`, `ANALISI_ARCHI_TESTO_SWEEP.py` | Chapter 5, "what did not work" |
| Hyperbolic T3, flat twin U3 and variants | `tesi_hyp*`, `tesi_u3_*`, `tesi_d32_*`, `ANALISI_IPERBOLIC*.py`, `ANALISI_D32.py`, `iperbolico_deg10.py` (T3 and U3 on folds 1-4 are trained in `tesi_cv_fold*`) | Chapter 6 and Appendix on hyperbolic variants |
| Initial residual for T3 and U3 | `tesi_res_*` | Appendix on hyperbolic variants |
| Comparison with TxGNN | `txgnn_benchmark/` | Chapter 7 |

## Known gaps

- `evaluation/ANALISI_IPERBOLICO_PILOTA.py` also lists the variants H1, H3, B1 and B3. Their 128-dimensional training notebooks are not included.
- One cell of `training/tesi_server.ipynb` is not valid Python (wrong indentation), as in the original notebook.
