# Precomputed Per-Pool Results and Summaries

This directory stores the complete uncompressed per-pool outputs and aggregated summary tables reported in the paper. All confirmation, revision, and downstream analysis scripts (`experiments/analyze_confirm.py`, `experiments/analyze_revision.py`, `experiments/analyze_downstream.py`) can be re-run directly on these files without re-extracting features or re-running estimators.

## Directory Layout

| Path | Contents | File Count |
|---|---|---:|
| `confirmation/per_pool/` | Held-out confirmation run (`experiments/run_confirm.py`), 6 tasks × K ∈ {5, 10} × seeds 35–64. Contains `rows_<task>_K<K>_s<seed>.csv` (39 estimators per pool) and `extra_<task>_K<K>_s<seed>.csv` (runtime, error correlation, canonical correlation, selected `C`). | 720 (360 rows + 360 extra) |
| `confirmation/summary/` | Outputs of `experiments/analyze_confirm.py` (`confirm.json`, `confirm.md`) and per-cell means (`cell_means_confirm.csv`). | 3 |
| `followups/per_pool/` | Follow-up experiments E1–E6 (`experiments/run_followups.py`), 6 tasks × K ∈ {5, 10, 20} × seeds 35–64. Contains `rows_<task>_K<K>_s<seed>.csv` and `extra_<task>_K<K>_s<seed>.csv`. | 1,080 (540 rows + 540 extra) |
| `followups/calibration/` | E5 calibration metrics on the official test split (`S0`), `calib_<task>_K<K>_s<seed>.csv`. | 540 |
| `followups/summary/` | Outputs of `experiments/analyze_followups.py` (`e1_quapy.csv`, `e2_app.csv`, `e3_extremeness.csv`, `e4_ablation.csv`, `e5_calib.csv`, `e5_l1_vs_K.csv`, `e5_spearman.csv`, `e6_downstream.csv`, `e_analysis.json`, `e_analysis.md`) plus `cell_means_new.csv`. | 11 |
| `revision/per_pool_priors/` | Revision experiments R1–R10 (`experiments/run_revision.py`), 6 tasks × K ∈ {5, 10} × seeds 15–64 (dev seeds 15–34 + held-out seeds 35–64). Compressed `.npz` archives `r_<task>_K<K>_s<seed>.npz` storing estimated prior vectors per pool. | 600 |
| `revision/summary/` | Outputs of `experiments/analyze_revision.py` (`r_dev_selection.csv`, `r_table.csv`, `r_strata.csv`, `r_shrink_sweep.csv`, `r_slope.csv`, `r_bias.csv`, `r_selector.csv`, `r_robust.csv`, `r_regret.csv`, `r_misc.csv`, `r_bins_ci.csv`, `r_analysis.json`, `r_analysis.md`) and the R11 downstream regret summaries (`d_regret.csv`, `d_analysis.md`). | 15 |
| `downstream/per_pool/` | Downstream regret experiment R11 (`experiments/run_downstream.py`), 6 tasks × K ∈ {5, 10} × seeds 35–64. Contains `d_<task>_K<K>_s<seed>.csv`. | 360 |

## Naming Conventions

- `<task>` ∈ `{pneumonia, breast, retina, derma, blood, organc}` (corresponding to MedMNIST+ 224px datasets `pneumoniamnist`, `breastmnist`, `retinamnist`, `dermamnist`, `bloodmnist`, `organcmnist`).
- `<K>` ∈ `{5, 10}` (and `20` in `followups/`), denoting `K` labeled training + `K` labeled validation images per class (`2K` labeled images per class total).
- `<seed>` ∈ `15..34` (development seeds, used only in `revision/` for hyperparameter selection) and `35..64` (30 held-out evaluation seeds).
- Scenarios in `scenario` column:
  - `S0`: official MedMNIST+ test split (`draw = 0`).
  - `S1a1`: 20 target pools of `n = 500` sampled with replacement from the test split under `Dirichlet(alpha = 1.0)` (`draw = 0..19`).
  - `S1a0.3`: 20 strong-shift target pools of `n = 500` under `Dirichlet(alpha = 0.3)` (`draw = 0..19`).
  - `APP` (in `followups/per_pool/` for binary tasks `pneumonia` and `breast`): 19 grid prevalences `app_p` ∈ `{0.05, 0.10, ..., 0.95}` × 5 draws each (`draw = 0..4`).

## Column Definitions

### `confirmation/per_pool/rows_*.csv` and `followups/per_pool/rows_*.csv`

| Column | Description |
|---|---|
| `l1` | L1 prior estimation error `sum_c |pi_hat_c - pi_true_c|` (`NaN` for `P0` unadjusted). |
| `ae` | Mean absolute error `l1 / C`. |
| `kld` | Smoothed KL divergence `KL(pi_true || pi_hat)` with Laplace smoothing `eps = 1 / (2n)`. |
| `acc` | Downstream classification accuracy (%) after applying Bayes-rule prior adjustment with `pi_hat` (or the method's own posteriors for `*own` rows). |
| `bacc` | Downstream balanced accuracy (%). |
| `nll` | Downstream negative log-likelihood (nats). |
| `task`, `K`, `seed`, `scenario`, `draw` | Pool identifiers. |
| `method` | Internal method code (see mapping table below). |
| `n` | Pool size (`500` for `S1a1`/`S1a0.3`/`APP`; official test size for `S0`). |
| `app_p` | (`followups/` only) Target positive-class prevalence for `APP` pools (`NaN` for `S0`/`S1a1`). |

### `confirmation/per_pool/extra_*.csv` and `followups/per_pool/extra_*.csv`

Per-`(task, K, seed)` metadata including wall-clock runtime (`sec`, `t_*` per method group), selected logistic-regression regularization constants (`C_dino`, `C_clip`, `C_bmc`), `nfold_p5`, descriptive error-correlation statistics (`err_corr`, `err_rate`, `pair_joint_err`), cross-encoder canonical correlations (`cc_top1`, `cc_top3`), and (`followups/`) the confirmation consistency check (`check_maxdiff`).

### `followups/calibration/calib_*.csv`

| Column | Description |
|---|---|
| `task`, `K`, `seed` | Run identifiers (`S0` official test split). |
| `posterior` | Posterior source: `LogAvg`, `BCTS_val`, `P5cal`, `LDA_uniform`, `LDA_pihat`. |
| `ece` | 15-bin top-label Expected Calibration Error. |
| `cw_ece` | 15-bin classwise Expected Calibration Error. |
| `nll`, `acc` | Negative log-likelihood and accuracy (%) on `S0`. |

### `revision/per_pool_priors/r_*.npz`

Arrays indexed along axis 0 over the 41 pools per `(task, K, seed)` (1 `S0` + 20 `S1a1` + 20 `S1a0.3`):
- Metadata: `scenario`, `draw`, `n`, `uniq` (fraction of unique test images in the bootstrap pool), `LRpca_C` (CV-selected `C` for `LRpca`).
- Prior vectors of shape `(41, C)`: `pi_true`, `P3`, `P4`, `P5`, `CC`, `P5map_a1`, `P5map_a5`, `P5map_a20`, `P5map_a50`, `A3`, `LRpca`, `T1` (`NaN` for dev seeds 15–34).
- EM convergence diagnostics: `it_P3`, `hit_P3`, `it_P4`, `hit_P4`, `it_P5`, `hit_P5`, `it_LRpca`, `hit_LRpca` (iteration count and whether the 500-iteration cap was hit).

### `downstream/per_pool/d_*.csv`

Columns: `task`, `K`, `seed`, `scenario`, `draw`, `method`, `n`, `nll`, `acc`, `bacc` for the downstream prior-adjustment comparison across `Oracle`, `P0`, `A3`, `P5`, `P5map_a1`, `P5map_a5`, `P5map_a20`, `P5map_a50`, `Shrink_0.90`, and `Shrink_0.95`.

## Method Code to Paper Name Mapping

| Internal Code | Paper Name |
|---|---|
| `Oracle` | Oracle Prior |
| `TrainFreq` | Training-Set Priors |
| `P0` | Unadjusted (LogAvg) |
| `P1` | Classify & Count (CC) |
| `P2` | Probabilistic Classify & Count (PCC) |
| `P3` | MLLS (EMQ, self-impl) |
| `Q_EMQ` | MLLS (EMQ, QuaPy 0.2.4) |
| `P4` | BCTS-MLLS |
| `P4cal` | BCTS-MLLS (calibrated head; same `pi_hat`) |
| `P5` | CV-BCTS-MLLS (5-fold CV) |
| `P5cal` | CV-BCTS-MLLS (2K calibrated ensemble) |
| `P5cal+A3` | 2K calibrated ensemble + LDA-EM prior |
| `P6` | ProbAvg-MLLS |
| `P7` | BBSE / ACC (self-impl) |
| `Q_ACC` | BBSE / ACC (QuaPy 0.2.4) |
| `P8` | PACC (self-impl) |
| `Q_PACC` | PACC (QuaPy 0.2.4) |
| `P9` | KDEy-ML (self-impl) |
| `Q_KDEy` | KDEy-ML (QuaPy 0.2.4) |
| `P10` | HDy (self-impl) |
| `Q_HDy` | HDy (QuaPy 0.2.4) |
| `Q_HDy_bin` | HDy binary direct (QuaPy 0.2.4, binary tasks only) |
| `P11` | DyS (self-impl) |
| `Q_DyS` | DyS (QuaPy 0.2.4) |
| `Q_DyS_bin` | DyS binary direct (QuaPy 0.2.4, binary tasks only) |
| `P12` | Per-Encoder MLLS |
| `P13` | MAP-EM |
| `P14` | Bayesian ACC (approx.) |
| `P15` | LEIP |
| `F1` | DFM-Linear |
| `F2` | DFM-RFF |
| `F3` | BAVARDAGE-style GMM |
| `F3own` | BAVARDAGE-style GMM (own posteriors) |
| `F4` | PADDLE |
| `F4own` | PADDLE (own posteriors) |
| `T1` | alpha-TIM (implicit prior) |
| `T1own` | alpha-TIM (own predictions, 2K/class) |
| `T2` | TransCLIP-FS |
| `T2own` | TransCLIP-FS (own posteriors) |
| `T5` | Zero-Shot EM |
| `C3` | AgreeT-EM |
| `CovEM` | Pool-Refined CovEM (`d=32`) |
| `CovEMown` | Pool-Refined CovEM (own posteriors) |
| `CovEM_d64` | Pool-Refined CovEM (`d=64`) |
| `CovEM_d16` | Pool-Refined CovEM (`d=16`) |
| `A1` | Block-Diagonal CovEM |
| `A2` | Per-Encoder CovEM |
| `A3` | **LDA-EM (ours, frozen `mu` & `Sigma`, `d=32`)** |
| `A3own` | LDA-EM (own LDA posteriors) |
| `A3_d8` | LDA-EM (`d=8`) |
| `A3_d16` | LDA-EM (`d=16`) |
| `A3_d64` | LDA-EM (`d=64`) |
| `A3_dino` | LDA-EM (DINOv2 only) |
| `A3_clip` | LDA-EM (CLIP only) |
| `A3_bmc` | LDA-EM (BiomedCLIP only) |
| `A3_emp` | LDA-EM (Empirical `Sigma`, no Ledoit-Wolf shrinkage) |
| `A3_diag` | LDA-EM (Diagonal Ledoit-Wolf `Sigma`) |
| `A3_qda` | LDA-EM (QDA class-specific Ledoit-Wolf `Sigma_y`) |
| `A3_pcaL` | LDA-EM (PCA fitted on labeled set `L` only, inductive) |
| `LRpca` | Logistic regression + CV-BCTS-MLLS on LDA-EM's PCA features (`revision/`) |
| `P5map_a{1,5,20,50}` | CV-BCTS-MLLS with Dirichlet MAP pseudocount `a` (`revision/`, `downstream/`) |
| `Shrink_{0.90,0.95}` | Uniform shrinkage `lam * P5 + (1 - lam) / C` (`revision/`, `downstream/`) |
