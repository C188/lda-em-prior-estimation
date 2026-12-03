"""Standalone implementation of LDA-EM for few-shot class-prior estimation.

Pipeline:
1. Per-encoder transductive PCA to ``n_components`` dimensions (on labeled + unlabeled features).
2. Shared-covariance Gaussian model (LDA) fitted exclusively on the labeled set,
   with Ledoit-Wolf shrinkage covariance.
3. Prior-only EM on the unlabeled pool with class means and shared covariance held fixed.
"""

from typing import Optional, Sequence, Tuple, Union

import numpy as np
from scipy.special import logsumexp
from sklearn.covariance import ledoit_wolf_shrinkage

FLOOR = 1e-6

ArrayLike2D = Union[np.ndarray, Sequence[np.ndarray]]


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    return logits - logsumexp(logits, axis=1, keepdims=True)


def _normalize_prior(prior: np.ndarray, floor: float = FLOOR) -> np.ndarray:
    p = np.clip(np.nan_to_num(np.asarray(prior, dtype=float), nan=0.0), floor, None)
    return p / p.sum()


def pca_project(
    X_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    n_components: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transductive PCA projection fitted on stacked [X_labeled; X_unlabeled].

    Parameters
    ----------
    X_labeled : np.ndarray of shape (n_labeled, D)
        Labeled feature matrix.
    X_unlabeled : np.ndarray of shape (n_unlabeled, D)
        Unlabeled pool feature matrix.
    n_components : int, default=32
        Number of principal components to retain.

    Returns
    -------
    Z_labeled : np.ndarray of shape (n_labeled, n_components)
    Z_unlabeled : np.ndarray of shape (n_unlabeled, n_components)
    Vt : np.ndarray
        Right singular vectors from SVD of the centered stacked matrix.
    mean : np.ndarray of shape (D,)
        Mean vector subtracted before projection.
    """
    X = np.vstack([X_labeled, X_unlabeled])
    mean = X.mean(axis=0)
    assert np.isfinite(X).all(), "Input features must be finite."
    try:
        _, _, Vt = np.linalg.svd(X - mean, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg

        _, _, Vt = scipy.linalg.svd(X - mean, full_matrices=False, lapack_driver="gesvd")
    components = Vt[:n_components].T
    return (X_labeled - mean) @ components, (X_unlabeled - mean) @ components, Vt, mean


def ledoit_wolf_cov(S: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Compute Ledoit-Wolf shrinkage covariance from sample scatter and residuals.

    Parameters
    ----------
    S : np.ndarray of shape (p, p)
        Sample covariance matrix ``residuals.T @ residuals / n``.
    residuals : np.ndarray of shape (n, p)
        Centered within-class residuals used to compute the shrinkage intensity.

    Returns
    -------
    cov : np.ndarray of shape (p, p)
        Shrunk covariance matrix ``(1 - delta) * S + delta * (tr(S) / p) * I``.
    """
    p = S.shape[0]
    delta = ledoit_wolf_shrinkage(residuals, assume_centered=True)
    mu = np.trace(S) / p
    return (1.0 - delta) * S + delta * mu * np.eye(p)


def _log_gaussian(Z: np.ndarray, means: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Class-conditional log Gaussian density up to the shared normalizing constant."""
    L_chol = np.linalg.cholesky(cov)
    L_inv = np.linalg.inv(L_chol)
    W = Z @ L_inv.T
    M = means @ L_inv.T
    return -0.5 * ((W ** 2).sum(axis=1)[:, None] - 2.0 * W @ M.T + (M ** 2).sum(axis=1)[None])


def _is_multi_encoder(X: ArrayLike2D) -> bool:
    return isinstance(X, (list, tuple))


def lda_em(
    X_labeled: ArrayLike2D,
    y_labeled: np.ndarray,
    X_unlabeled: ArrayLike2D,
    n_classes: Optional[int] = None,
    n_components: Optional[int] = 32,
    max_iter: int = 200,
    tol: float = 1e-6,
    return_posteriors: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Estimate target-pool class priors via LDA-EM.

    Parameters
    ----------
    X_labeled : np.ndarray or sequence of np.ndarray
        Labeled features of shape ``(n_labeled, D)`` for a single encoder, or a
        sequence of arrays ``[(n_labeled, D_m), ...]`` for multiple encoders.
    y_labeled : np.ndarray of shape (n_labeled,)
        Integer class labels in ``{0, ..., C - 1}``.
    X_unlabeled : np.ndarray or sequence of np.ndarray
        Unlabeled pool features matching the structure of ``X_labeled``.
    n_classes : int, optional
        Number of classes ``C``. Inferred as ``int(np.max(y_labeled)) + 1`` if omitted.
    n_components : int or None, default=32
        Per-encoder PCA dimension. Pass ``None`` to skip PCA and operate directly
        on the provided features.
    max_iter : int, default=200
        Maximum number of prior-only EM iterations.
    tol : float, default=1e-6
        L1 convergence tolerance on the prior vector.
    return_posteriors : bool, default=False
        If True, return ``(pi_hat, posteriors)`` where ``posteriors`` has shape
        ``(n_unlabeled, C)``; otherwise return ``pi_hat`` alone.

    Returns
    -------
    pi_hat : np.ndarray of shape (C,)
        Estimated target-pool class prior (floored at ``1e-6`` and normalized).
    posteriors : np.ndarray of shape (n_unlabeled, C), optional
        LDA posterior responsibilities under ``pi_hat`` (returned when ``return_posteriors=True``).
    """
    yL = np.asarray(y_labeled, dtype=int)
    C = int(n_classes) if n_classes is not None else int(np.max(yL)) + 1

    if _is_multi_encoder(X_labeled):
        if not _is_multi_encoder(X_unlabeled) or len(X_labeled) != len(X_unlabeled):
            raise ValueError("X_labeled and X_unlabeled must have the same number of encoders.")
        if n_components is not None:
            proj = [pca_project(xl, xu, n_components) for xl, xu in zip(X_labeled, X_unlabeled)]
            ZL = np.hstack([p[0] for p in proj])
            ZU = np.hstack([p[1] for p in proj])
        else:
            ZL = np.hstack(list(X_labeled))
            ZU = np.hstack(list(X_unlabeled))
    else:
        if _is_multi_encoder(X_unlabeled):
            raise ValueError("X_labeled and X_unlabeled must both be single arrays or both be sequences.")
        if n_components is not None:
            ZL, ZU, _, _ = pca_project(X_labeled, X_unlabeled, n_components)
        else:
            ZL = np.asarray(X_labeled)
            ZU = np.asarray(X_unlabeled)

    # Fit shared-covariance Gaussian parameters on the labeled set only.
    RL = np.eye(C)[yL]
    nL = len(ZL)
    means = (RL.T @ ZL) / RL.sum(axis=0)[:, None]
    residuals = ZL - means[yL]
    S = residuals.T @ residuals / nL
    cov = ledoit_wolf_cov(S, residuals)

    # Prior-only EM on the unlabeled pool with (means, cov) frozen.
    log_lik = _log_gaussian(ZU, means, cov)
    pi = np.ones(C, dtype=float) / C
    for _ in range(max_iter):
        resp = np.exp(_log_softmax(np.log(pi)[None] + log_lik))
        new_pi = _normalize_prior(resp.mean(axis=0))
        done = np.abs(new_pi - pi).sum() < tol
        pi = new_pi
        if done:
            break

    posteriors = np.exp(_log_softmax(np.log(pi)[None] + log_lik))
    if return_posteriors:
        return pi, posteriors
    return pi


def prior_adjust(
    log_probs: np.ndarray,
    pi_hat: np.ndarray,
    pi_train: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply Bayes-rule prior-shift adjustment to classifier log-posteriors.

    Computes:
        ``log_softmax(log_probs + log(pi_hat) - log(pi_train))``

    When ``pi_train`` is ``None``, a balanced training prior ``1 / C`` is assumed,
    which reduces to ``log_softmax(log_probs + log(pi_hat * C))``.

    Parameters
    ----------
    log_probs : np.ndarray of shape (N, C)
        Log-probabilities (or logits) produced by a classifier trained under ``pi_train``.
    pi_hat : np.ndarray of shape (C,)
        Estimated target-pool class prior.
    pi_train : np.ndarray of shape (C,), optional
        Training class prior. Defaults to uniform ``1 / C`` when omitted.

    Returns
    -------
    adjusted_log_probs : np.ndarray of shape (N, C)
        Normalized prior-adjusted log-posteriors.
    """
    log_probs = np.asarray(log_probs, dtype=float)
    pi_hat = np.asarray(pi_hat, dtype=float)
    C = log_probs.shape[1]
    if pi_train is None:
        return _log_softmax(log_probs + np.log(pi_hat * C)[None])
    pi_train = np.asarray(pi_train, dtype=float)
    return _log_softmax(log_probs + np.log(pi_hat)[None] - np.log(pi_train)[None])
