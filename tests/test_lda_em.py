"""Numerical equivalence tests between standalone lda_em and experiments.methods."""

import numpy as np
import pytest

from experiments import methods as M
from lda_em import lda_em, pca_project, prior_adjust


@pytest.mark.parametrize("n_classes,n_enc,d_raw,d_pca,seed", [
    (2, 1, 64, 16, 0),
    (5, 3, 128, 32, 1),
    (8, 3, 96, 32, 2),
    (11, 3, 80, 16, 3),
])
def test_lda_em_matches_experiments_methods(n_classes, n_enc, d_raw, d_pca, seed):
    rng = np.random.default_rng(seed)
    shots = 10
    n_pool = 250
    yL = np.repeat(np.arange(n_classes), shots)
    pi_true = rng.dirichlet(np.ones(n_classes))
    yP = rng.choice(n_classes, size=n_pool, p=pi_true)

    XL_list = []
    XP_list = []
    for _ in range(n_enc):
        means = rng.normal(0.0, 0.5, size=(n_classes, d_raw))
        xl = means[yL] + rng.normal(0.0, 1.0, size=(len(yL), d_raw))
        xp = means[yP] + rng.normal(0.0, 1.0, size=(n_pool, d_raw))
        XL_list.append(xl)
        XP_list.append(xp)

    # Reference implementation from experiments.methods
    proj_ref = [M.pca_proj(xl, xp, d_pca) for xl, xp in zip(XL_list, XP_list)]
    ZL_ref = np.hstack([p[0] for p in proj_ref])
    ZP_ref = np.hstack([p[1] for p in proj_ref])
    pi_ref, post_ref, _ = M.gmm_em(ZL_ref, yL, ZP_ref, n_classes, mode="fixed")

    # Standalone lda_em implementation
    if n_enc == 1:
        pi_new, post_new = lda_em(
            XL_list[0], yL, XP_list[0], n_classes=n_classes, n_components=d_pca, return_posteriors=True
        )
    else:
        pi_new, post_new = lda_em(
            XL_list, yL, XP_list, n_classes=n_classes, n_components=d_pca, return_posteriors=True
        )

    assert np.max(np.abs(pi_new - pi_ref)) < 1e-12
    assert np.max(np.abs(post_new - post_ref)) < 1e-12


def test_lda_em_skip_pca_matches_gmm_em_fixed():
    rng = np.random.default_rng(123)
    C = 4
    yL = np.repeat(np.arange(C), 12)
    ZL = rng.normal(size=(len(yL), 24))
    ZP = rng.normal(size=(150, 24))

    pi_ref, post_ref, _ = M.gmm_em(ZL, yL, ZP, C, mode="fixed")
    pi_new, post_new = lda_em(ZL, yL, ZP, n_classes=C, n_components=None, return_posteriors=True)

    assert np.max(np.abs(pi_new - pi_ref)) < 1e-12
    assert np.max(np.abs(post_new - post_ref)) < 1e-12


def test_pca_project_matches_methods_pca_proj():
    rng = np.random.default_rng(7)
    XL = rng.normal(size=(40, 64))
    XP = rng.normal(size=(120, 64))
    zL_ref, zP_ref, Vt_ref, m_ref = M.pca_proj(XL, XP, 16)
    zL_new, zP_new, Vt_new, m_new = pca_project(XL, XP, 16)

    assert np.max(np.abs(zL_new - zL_ref)) < 1e-12
    assert np.max(np.abs(zP_new - zP_ref)) < 1e-12
    assert np.max(np.abs(Vt_new - Vt_ref)) < 1e-12
    assert np.max(np.abs(m_new - m_ref)) < 1e-12


def test_prior_adjust_matches_confirm_metrics():
    rng = np.random.default_rng(99)
    C = 5
    Lbase = M.lsm(rng.normal(size=(100, C)))
    pi_hat = M.norm_prior(rng.dirichlet(np.ones(C)))
    pi_unif = np.ones(C) / C

    ref = M.lsm(Lbase + np.log(pi_hat * C)[None])
    adj_default = prior_adjust(Lbase, pi_hat)
    adj_explicit = prior_adjust(Lbase, pi_hat, pi_train=pi_unif)

    assert np.max(np.abs(adj_default - ref)) < 1e-12
    assert np.max(np.abs(adj_explicit - ref)) < 1e-12
    assert np.allclose(np.exp(adj_default).sum(axis=1), 1.0, atol=1e-12)
