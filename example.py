"""Minimal example demonstrating LDA-EM class-prior estimation and prior adjustment.

Runs out-of-the-box on synthetic multi-encoder features without any downloads:
    python example.py

Optionally runs on pre-extracted MedMNIST+ features:
    python example.py --feats-dir /path/to/feats --task blood --shots 10 --seed 35
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lda_em import lda_em, prior_adjust


def _nll(log_probs: np.ndarray, y: np.ndarray) -> float:
    return float(-log_probs[np.arange(len(y)), y].mean())


def _acc(log_probs: np.ndarray, y: np.ndarray) -> float:
    return float((log_probs.argmax(axis=1) == y).mean() * 100.0)


def run_synthetic(seed: int = 42) -> None:
    """Demonstrate LDA-EM on synthetic 3-encoder features under strong label shift."""
    rng = np.random.default_rng(seed)
    n_classes = 4
    shots_per_class = 10  # 2K labeled total per class if split into train/val
    n_pool = 600
    dims = (128, 128, 128)

    pi_true = np.array([0.60, 0.25, 0.10, 0.05])
    y_labeled = np.repeat(np.arange(n_classes), shots_per_class)
    y_pool = rng.choice(n_classes, size=n_pool, p=pi_true)
    pi_emp = np.bincount(y_pool, minlength=n_classes) / n_pool

    X_labeled_list = []
    X_pool_list = []
    for d in dims:
        # Shared covariance structure across classes with L2-normalized features
        means = rng.normal(0.0, 0.6, size=(n_classes, d))
        A = rng.normal(0.0, 0.15, size=(d, d))
        cov = A @ A.T + np.eye(d)
        L_chol = np.linalg.cholesky(cov)

        xl = means[y_labeled] + rng.normal(size=(len(y_labeled), d)) @ L_chol.T
        xp = means[y_pool] + rng.normal(size=(n_pool, d)) @ L_chol.T
        xl /= np.linalg.norm(xl, axis=1, keepdims=True)
        xp /= np.linalg.norm(xp, axis=1, keepdims=True)
        X_labeled_list.append(xl)
        X_pool_list.append(xp)

    # Fit a simple log-averaged multi-encoder linear classifier on the balanced labeled set
    log_probs_members = []
    for xl, xp in zip(X_labeled_list, X_pool_list):
        sc = StandardScaler().fit(xl)
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(xl), y_labeled)
        probs = clf.predict_proba(sc.transform(xp))
        log_probs_members.append(np.log(probs + 1e-12))
    raw_log_probs = np.mean(log_probs_members, axis=0)
    raw_log_probs -= np.logaddexp.reduce(raw_log_probs, axis=1, keepdims=True)

    # Estimate target-pool class priors with LDA-EM (no hyperparameter tuning)
    pi_hat = lda_em(X_labeled_list, y_labeled, X_pool_list, n_classes=n_classes, n_components=32)

    # Adjust classifier posteriors using the estimated prior (balanced labeled training set)
    adj_log_probs = prior_adjust(raw_log_probs, pi_hat)

    l1_err = float(np.abs(pi_hat - pi_emp).sum())
    print("=== Synthetic 3-encoder label-shift demo ===")
    print(f"True pool prior      : {np.round(pi_emp, 4)}")
    print(f"LDA-EM estimated     : {np.round(pi_hat, 4)}")
    print(f"L1 prior error       : {l1_err:.4f}")
    print(f"Unadjusted classifier: Acc = {_acc(raw_log_probs, y_pool):.2f}%, NLL = {_nll(raw_log_probs, y_pool):.4f}")
    print(f"Prior-adjusted (A3)  : Acc = {_acc(adj_log_probs, y_pool):.2f}%, NLL = {_nll(adj_log_probs, y_pool):.4f}")


def run_medmnist(feats_dir: Path, task: str, shots: int, seed: int) -> None:
    """Run LDA-EM on pre-extracted MedMNIST+ features (DINOv2, CLIP, BiomedCLIP)."""
    backbones = ("dinov2", "clip", "biomedclip")
    data = {b: dict(np.load(feats_dir / f"{task}mnist_{b}.npz")) for b in backbones}
    y_train_all = data["dinov2"]["y_train"]
    y_val_all = data["dinov2"]["y_val"]
    y_test = data["dinov2"]["y_test"]
    n_classes = len(np.unique(y_train_all))

    rng = np.random.default_rng(seed)

    def sample_kshot(y: np.ndarray, k: int) -> np.ndarray:
        return np.concatenate([rng.permutation(np.where(y == c)[0])[:k] for c in range(n_classes)])

    tr_idx = sample_kshot(y_train_all, shots)
    va_idx = sample_kshot(y_val_all, shots)
    y_labeled = np.concatenate([y_train_all[tr_idx], y_val_all[va_idx]])

    X_labeled = [np.vstack([data[b]["X_train"][tr_idx], data[b]["X_val"][va_idx]]) for b in backbones]
    X_test = [data[b]["X_test"] for b in backbones]

    pi_true = np.bincount(y_test, minlength=n_classes) / len(y_test)
    pi_hat = lda_em(X_labeled, y_labeled, X_test, n_classes=n_classes, n_components=32)

    print(f"=== MedMNIST+ ({task}mnist, K={shots}, seed={seed}, official test split) ===")
    print(f"True test prior  : {np.round(pi_true, 4)}")
    print(f"LDA-EM estimated : {np.round(pi_hat, 4)}")
    print(f"L1 prior error   : {np.abs(pi_hat - pi_true).sum():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LDA-EM usage example.")
    parser.add_argument("--feats-dir", type=Path, default=None, help="Optional directory with MedMNIST+ .npz features.")
    parser.add_argument("--task", type=str, default="blood", help="MedMNIST+ task prefix (e.g., blood, pneumonia).")
    parser.add_argument("--shots", type=int, default=10, help="Shots per class per split (train/val).")
    parser.add_argument("--seed", type=int, default=35, help="Random seed.")
    args = parser.parse_args()

    if args.feats_dir is None:
        run_synthetic(seed=args.seed)
    else:
        run_medmnist(args.feats_dir, args.task, args.shots, args.seed)


if __name__ == "__main__":
    main()
