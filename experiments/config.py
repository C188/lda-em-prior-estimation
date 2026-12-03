"""Centralized path configuration for all experiment and analysis scripts.

Override default paths with environment variables:
- ``FEATS_DIR``: directory containing extracted MedMNIST+ feature files
  (``<task>mnist_{dinov2,clip,biomedclip}.npz`` and ``<task>mnist_{clip,biomedclip}_text.npy``).
- ``OUT_DIR``: root output directory for experiment results and summaries.
  Defaults to ``<repo_root>/results`` so that analysis scripts can run directly
  on the precomputed per-pool results shipped in this repository.
- ``DEV_ROWS_DIR``: optional directory containing dev-seed (15-34) reference CSV rows
  for consistency self-checks in ``run_revision.py``.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FEATS_DIR = Path(os.environ.get("FEATS_DIR", str(REPO_ROOT / "data" / "feats")))
OUT_DIR = Path(os.environ.get("OUT_DIR", str(REPO_ROOT / "results")))

# Confirmation run (held-out seeds 35-64, K in {5, 10})
CONFIRM_DIR = OUT_DIR / "confirmation"
CONFIRM_ROWS_DIR = CONFIRM_DIR / "per_pool"
CONFIRM_SMOKE_DIR = CONFIRM_DIR / "smoke"
CONFIRM_SUMMARY_DIR = CONFIRM_DIR / "summary"

# Follow-up experiments E1-E6 (held-out seeds 35-64, K in {5, 10, 20})
FOLLOWUP_DIR = OUT_DIR / "followups"
FOLLOWUP_ROWS_DIR = FOLLOWUP_DIR / "per_pool"
FOLLOWUP_CALIB_DIR = FOLLOWUP_DIR / "calibration"
FOLLOWUP_PIS_DIR = FOLLOWUP_DIR / "per_pool_priors"
FOLLOWUP_SMOKE_DIR = FOLLOWUP_DIR / "smoke"
FOLLOWUP_SUMMARY_DIR = FOLLOWUP_DIR / "summary"

# Revision experiments R1-R10 (dev seeds 15-34 + held-out seeds 35-64, K in {5, 10})
REVISION_DIR = OUT_DIR / "revision"
REVISION_PIS_DIR = REVISION_DIR / "per_pool_priors"
REVISION_EXTRA_DIR = REVISION_DIR / "extra"
REVISION_SMOKE_DIR = REVISION_DIR / "smoke"
REVISION_SUMMARY_DIR = REVISION_DIR / "summary"

# Optional dev-seed reference rows (seeds 15-34) for run_revision.py consistency check
DEV_ROWS_DIR = Path(os.environ.get("DEV_ROWS_DIR", str(OUT_DIR / "dev" / "per_pool")))

# Downstream regret experiment R11 (held-out seeds 35-64, K in {5, 10})
DOWNSTREAM_DIR = OUT_DIR / "downstream"
DOWNSTREAM_ROWS_DIR = DOWNSTREAM_DIR / "per_pool"
DOWNSTREAM_SUMMARY_DIR = DOWNSTREAM_DIR / "summary"
