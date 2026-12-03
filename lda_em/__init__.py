"""LDA-EM: tuning-free class-prior estimation on frozen foundation-model features."""

from .lda_em import (
    FLOOR,
    lda_em,
    ledoit_wolf_cov,
    pca_project,
    prior_adjust,
)

__all__ = [
    "FLOOR",
    "lda_em",
    "ledoit_wolf_cov",
    "pca_project",
    "prior_adjust",
]
