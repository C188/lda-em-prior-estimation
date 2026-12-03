# LDA-EM: Few-Shot Class-Prior Estimation on Frozen Foundation-Model Features

Code and complete per-pool experimental results for the paper **"Tuning-free class-prior estimation for few-shot classifiers on frozen foundation-model features"** *(working title)*.

## Overview

`LDA-EM` (`A3` in the experimental logs) estimates target-pool class priors under label shift using only a small balanced labeled set and an unlabeled target pool of frozen foundation-model embeddings—with **no hyperparameter tuning, no cross-validation, and no held-out calibration split**:

1. **Per-encoder transductive PCA (`d = 32`)**: stack labeled and unlabeled features per encoder, center, and project onto the top `d` principal components, then horizontally concatenate across encoders.
2. **Labeled-only Ledoit–Wolf LDA**: fit class means $\mu_c$ and a single shared covariance matrix $\Sigma$ with Ledoit–Wolf shrinkage exclusively on the labeled set.
3. **Prior-only EM**: hold $(\mu_c, \Sigma)$ fixed and run EM on the unlabeled pool to update only the class prior vector $\hat{\pi}$ (tolerance `1e-6`, max `200` iterations, floor `1e-6`).
4. **Bayes-rule prior adjustment**: adjust any classifier's log-posteriors using $\log \hat{\pi} - \log \pi_{\text{train}}$.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── example.py                  # Minimal runnable demo (synthetic data by default; optional MedMNIST+ mode)
├── lda_em/                     # Standalone, reusable LDA-EM implementation
│   ├── __init__.py
│   └── lda_em.py               # lda_em(), pca_project(), ledoit_wolf_cov(), prior_adjust()
├── tests/
│   └── test_lda_em.py          # Numerical equivalence tests against experiments/methods.py (< 1e-12)
├── features/                   # MedMNIST+ download and GPU feature/text extraction
│   ├── download_medmnist.sh
│   ├── extract_dinov2_clip.py
│   └── extract_biomedclip_and_text.py
├── experiments/                # Full benchmark runners and analysis scripts
│   ├── config.py               # Centralized paths (overridable via FEATS_DIR, OUT_DIR)
│   ├── methods.py              # All 39 estimators (including ported external baselines)
│   ├── run_confirm.py          # Confirmation run (held-out seeds 35-64)
│   ├── analyze_confirm.py
│   ├── run_followups.py        # Follow-up experiments E1-E6 (held-out seeds 35-64)
│   ├── analyze_followups.py
│   ├── run_revision.py         # Revision experiments R1-R10 (dev 15-34 + held-out 35-64)
│   ├── analyze_revision.py
│   ├── run_downstream.py       # Downstream regret experiment R11 (held-out seeds 35-64)
│   ├── analyze_downstream.py
│   └── launch_all.sh           # End-to-end xargs-parallel reproduction script
└── results/                    # Precomputed per-pool results and summary tables (uncompressed)
    ├── README.md               # Directory guide, column schemas, and method-code mapping
    ├── confirmation/
    ├── followups/
    ├── revision/
    └── downstream/
```

## Quick Start

### 1. Installation

Tested with Python 3.8 (core experiments run on CPU; GPU is only needed if re-extracting image/text features):

```bash
pip install -r requirements.txt
```

If you only want to use the standalone `lda_em` package (no QuaPy/PyTorch/Transformers needed), only `numpy`, `scipy`, and `scikit-learn` are required.

### 2. Run the Minimal Example

`example.py` runs out of the box on synthetic 3-encoder data without any downloads:

```bash
python example.py
```

### 3. Use `lda_em` on Your Own Features

```python
import numpy as np
from lda_em import lda_em, prior_adjust

# Single encoder: X_labeled (n_L, D), X_unlabeled (n_U, D)
# Multi-encoder: lists of arrays [X_L_1, X_L_2, ...], [X_U_1, X_U_2, ...]
pi_hat = lda_em(
    X_labeled=[XL_dino, XL_clip, XL_biomedclip],
    y_labeled=y_labeled,
    X_unlabeled=[XU_dino, XU_clip, XU_biomedclip],
    n_classes=C,
    n_components=32,
)

# Adjust classifier log-posteriors (omit pi_train when the labeled training set is balanced)
adjusted_log_probs = prior_adjust(raw_log_probs, pi_hat, pi_train=None)
```

Verify numerical equivalence between `lda_em/` and `experiments/methods.py`:

```bash
pytest tests/
```

## Reproducing Tables Directly from Precomputed Results

All per-pool results are shipped uncompressed in [`results/`](results/README.md). You can reproduce the confirmation, revision, and downstream summary tables immediately on CPU without downloading datasets or re-running estimators:

```bash
python -m experiments.analyze_confirm
python -m experiments.analyze_revision
python -m experiments.analyze_downstream
```

By default, `OUT_DIR` points to `./results`. To write freshly generated summaries to a separate directory while reading from your own output tree, set `OUT_DIR=/path/to/out`.

> **Note on `analyze_followups.py`**: `experiments/analyze_followups.py` additionally loads `y_train` and `y_test` from `$FEATS_DIR/<task>mnist_dinov2.npz` to verify the E3 `TrainFreq` prior-reconstruction check. All precomputed E1–E6 summary CSVs and JSON are already available in `results/followups/summary/`.

## Reproducing the Paper from Scratch

### Seed Protocol

- **Development seeds (`15–34`, 20 seeds)**: used strictly for hyperparameter selection (shrinkage $\lambda^*$, MAP pseudocount $a^*$, selector thresholds $\tau^*$) in the revision analysis (`experiments/run_revision.py`, `experiments/analyze_revision.py`).
- **Held-out evaluation seeds (`35–64`, 30 seeds)**: used for all reported confirmation, follow-up (E1–E6), revision (R1–R10), and downstream regret (R11) results.

### Step 1: Download MedMNIST+ (224px)

Downloads the 6 MedMNIST+ v3.0 224px datasets (`breastmnist`, `retinamnist`, `pneumoniamnist`, `organcmnist`, `dermamnist`, `bloodmnist`) from Zenodo record [10519652](https://zenodo.org/records/10519652) (CC BY 4.0), verifies MD5 checksums, and unpacks `.npy` arrays:

```bash
MEDMNIST_DIR=./data/medmnist bash features/download_medmnist.sh
```

### Step 2: Extract Frozen Foundation-Model Features (GPU Required)

Extracts L2-normalized image embeddings and class-name text embeddings using:
- `facebook/dinov2-base`
- `openai/clip-vit-large-patch14`
- `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`

```bash
python features/extract_dinov2_clip.py --data ./data/medmnist --out ./data/feats
python features/extract_biomedclip_and_text.py all --data ./data/medmnist --out ./data/feats
```

### Step 3: Run Experiments and Analyses (CPU)

Set `FEATS_DIR` and `OUT_DIR` (all paths are centralized in `experiments/config.py`) and run the stages in order:

```bash
export FEATS_DIR=./data/feats
export OUT_DIR=./reproduced_results

# 1. Confirmation run (6 tasks x K in {5, 10} x seeds 35-64; ~45 CPU hours total, dominated by alpha-TIM)
python -m experiments.run_confirm <task> <K> <seed>
python -m experiments.analyze_confirm

# 2. Follow-ups E1-E6 (6 tasks x K in {5, 10, 20} x seeds 35-64)
python -m experiments.run_followups <task> <K> <seed>
python -m experiments.analyze_followups

# 3. Revision R1-R10 (6 tasks x K in {5, 10} x seeds 15-64)
python -m experiments.run_revision <task> <K> <seed>
python -m experiments.analyze_revision

# 4. Downstream regret R11 (6 tasks x K in {5, 10} x seeds 35-64)
python -m experiments.run_downstream <task> <K> <seed>
python -m experiments.analyze_downstream
```

Or run the entire CPU pipeline with `xargs` parallelism:

```bash
FEATS_DIR=./data/feats OUT_DIR=./reproduced_results WORKERS=16 bash experiments/launch_all.sh
```

**Approximate CPU runtime**: On CPU with single-threaded workers (`OMP_NUM_THREADS=1`), the confirmation run (`360` jobs × `41` pools × `39` methods) takes approximately **45 CPU hours** in total (about ~3 wall-clock hours with 16 workers), with `alpha-TIM` (`T1`) being the slowest individual baseline. Follow-ups (E1–E6) and downstream (R11) are substantially faster; revision (R1–R10) runs `alpha-TIM` only on held-out seeds `35–64`. Every runner also supports `--smoke` (confirmation, follow-ups, revision) for quick sanity checks.

## Attribution for Ported External Baselines

To benchmark all methods on identical frozen features under a single CPU harness without vendoring external repositories, `experiments/methods.py` contains faithful NumPy/PyTorch-CPU ports of the following methods:

- **BAVARDAGE**: Hu et al., *"Adaptive Dimension Reduction and Variational Inference for Transductive Few-Shot Classification"* (AISTATS 2023), ported from `yhu01/BAVARDAGE` (`bavardage.py`, `vb_equi_iso.py`).
- **PADDLE**: Martin et al., *"Towards Practical Few-Shot Query Sets: Transductive Minimum Description Length Inference"* (NeurIPS 2022), ported from `SegoleneMartin/PADDLE` (`src/methods/paddle.py`).
- **$\alpha$-TIM**: Veilleux et al., *"Realistic Evaluation of Transductive Few-Shot Learning"* (NeurIPS 2021), ported from `oveilleux/Realistic_Transductive_Few_Shot` (Dirichlet configuration).
- **TransCLIP-FS**: Zanella et al., *"Boosting Vision-Language Models with Transduction"* (NeurIPS 2024), ported from `MaxZanella/transduction-for-vlms` (`TransCLIP_solver`, few-shot mode).
- **LEIP**: Zhang, Batista, and Kanhere, arXiv:2604.01651 (Algorithm 1).
- **Quantification verification (E1)**: evaluated directly against [QuaPy](https://github.com/HLT-ISTI/QuaPy) `0.2.4`.

## License

This repository is released under the [MIT License](LICENSE). MedMNIST+ v3.0 data are distributed under CC BY 4.0 by their original authors (Zenodo record 10519652).
