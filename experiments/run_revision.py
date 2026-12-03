"""Revision experiments R1-R10 (frozen protocol), dev seeds 15-34 and held-out seeds 35-64.

Usage:
    python -m experiments.run_revision <task> <K> <seed> [--smoke]
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score

import torch
torch.set_num_threads(1)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments import config
    from experiments import methods as M
    from experiments.methods import lsm, norm_prior, em_prior, onehot
else:
    from . import config
    from . import methods as M
    from .methods import lsm, norm_prior, em_prior, onehot

FEATS = config.FEATS_DIR
OUT = config.REVISION_DIR
BBS = ("dinov2", "clip", "biomedclip")
CGRID = [0.01, 0.1, 1, 10]
EPS = 1e-12
NPOOL = 500
NDRAW = 20


def kshot(y, K, rng):
    idx = []
    for c in np.unique(y):
        p = rng.permutation(np.where(y == c)[0])
        idx.append(p[:K])
    return np.concatenate(idx)


def fit_val(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    best = (-1, None, None)
    for c in CGRID:
        clf = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(Xtr), ytr)
        a = (clf.predict(sc.transform(Xva)) == yva).mean()
        if a > best[0]:
            best = (a, clf, c)
    clf = best[1]
    return (lambda X: clf.predict_proba(sc.transform(X))), best[2]


def fit_C(X, y, c):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))


def metrics(Lbase, y, pi_hat, pi_true, C):
    Lc = lsm(Lbase + np.log(pi_hat * C)[None]) if pi_hat is not None else lsm(Lbase)
    pred = Lc.argmax(1)
    n = len(y)
    e = 1.0 / (2 * n)
    if pi_hat is None:
        l1 = ae = kld = np.nan
    else:
        l1 = np.abs(pi_hat - pi_true).sum()
        ae = l1 / C
        ps, qs = (pi_true + e) / (1 + e * C), (pi_hat + e) / (1 + e * C)
        kld = (ps * np.log(ps / qs)).sum()
    return dict(
        l1=l1,
        ae=ae,
        kld=kld,
        acc=(pred == y).mean() * 100,
        bacc=balanced_accuracy_score(y, pred) * 100,
        nll=-Lc[np.arange(n), y].mean(),
    )


def em_count(logp, C, iters=500, tol=1e-8, map_a=None):
    pi = np.ones(C) / C
    N = len(logp)
    it_used = iters
    hit = True
    for it in range(iters):
        post = np.exp(lsm(logp + np.log(pi)))
        new = post.mean(0) if map_a is None else (post.sum(0) + map_a) / (N + C * map_a)
        if np.abs(new - pi).sum() < tol:
            pi = new
            it_used = it + 1
            hit = False
            break
        pi = new
    return norm_prior(pi), it_used, hit


def run(task, K, seed, smoke=False):
    assert 15 <= seed <= 64, "seeds 15-64"
    assert K in (5, 10), "K must be 5 or 10"
    t0 = time.time()

    Z = {b: dict(np.load(FEATS / f"{task}mnist_{b}.npz")) for b in BBS}
    ytr_all, yva_all, yte = Z["dinov2"]["y_train"], Z["dinov2"]["y_val"], Z["dinov2"]["y_test"]
    C = len(np.unique(ytr_all))
    pi_trainfreq = np.bincount(ytr_all, minlength=C) / len(ytr_all)

    if smoke:
        _rng = np.random.default_rng(0)
        _logp = _rng.normal(size=(50, C))
        _pi_em, _it_em, _hit_em = em_count(_logp, C)
        assert np.array_equal(_pi_em, em_prior(_logp, C)), "em_count mismatch with em_prior"

    rows_dir = config.CONFIRM_ROWS_DIR if seed >= 35 else config.DEV_ROWS_DIR
    ref_path = rows_dir / f"rows_{task}_K{K}_s{seed}.csv"
    rows_ref = pd.read_csv(ref_path) if ref_path.exists() else None

    def ref_l1(scen, draw, method):
        if rows_ref is None:
            return None
        sel = rows_ref[
            (rows_ref["scenario"] == scen)
            & (rows_ref["draw"] == draw)
            & (rows_ref["method"] == method)
        ]
        if len(sel) == 0:
            raise RuntimeError(f"missing reference l1 for {scen} draw={draw} method={method}")
        return float(sel["l1"].iloc[0])

    rng = np.random.default_rng(seed)
    tr = kshot(ytr_all, K, rng)
    va = kshot(yva_all, K, rng)
    ytr, yva = ytr_all[tr], yva_all[va]
    Xtr = {b: Z[b]["X_train"][tr] for b in BBS}
    Xva = {b: Z[b]["X_val"][va] for b in BBS}
    Xte = {b: Z[b]["X_test"] for b in BBS}
    yL = np.concatenate([ytr, yva])
    XL = {b: np.vstack([Xtr[b], Xva[b]]) for b in BBS}

    # ---- main ensemble
    heads, Cs = {}, {}
    for b in BBS:
        heads[b], Cs[b] = fit_val(Xtr[b], ytr, Xva[b], yva)
    Pte = np.stack([heads[b](Xte[b]) for b in BBS])
    Lte = np.log(Pte + EPS)
    Ens_te = lsm(Lte.mean(0))
    Pva = np.stack([heads[b](Xva[b]) for b in BBS])
    Ens_va = lsm(np.log(Pva + EPS).mean(0))
    T4, b4 = M.bcts(Ens_va, yva, C)
    ProbAvg_te = np.log(Pte.mean(0) + EPS)

    # ---- 2-fold swap cross-fit on L (order: val part, train part -> reorder to yL order = [train; val])
    swap = {b: fit_C(Xva[b], yva, Cs[b]) for b in BBS}
    Ptr_sw = np.stack([swap[b](Xtr[b]) for b in BBS])
    Lcf = lsm(np.concatenate([np.log(Ptr_sw + EPS).mean(0), np.log(Pva + EPS).mean(0)], 0))
    Pcf = np.exp(Lcf)
    predcf = Lcf.argmax(1)
    recall = np.array([(predcf[yL == c] == c).mean() for c in range(C)])

    # ---- P5 strengthened: C by CV-NLL on L, cross-fitted BCTS
    nfold = int(max(2, min(5, np.bincount(yL).min())))
    skf = StratifiedKFold(nfold, shuffle=True, random_state=seed)
    folds = list(skf.split(XL["dinov2"], yL))
    oof_logp = []
    P5_te_members = []
    for b in BBS:
        best = (np.inf, None, None)
        for c in CGRID:
            oof = np.zeros((len(yL), C))
            for a_, h_ in folds:
                f = fit_C(XL[b][a_], yL[a_], c)
                oof[h_] = f(XL[b][h_])
            nll = -np.log(oof[np.arange(len(yL)), yL] + EPS).mean()
            if nll < best[0]:
                best = (nll, c, oof)
        oof_logp.append(np.log(best[2] + EPS))
        P5_te_members.append(np.log(fit_C(XL[b], yL, best[1])(Xte[b]) + EPS))
    Ens_oof = lsm(np.mean(oof_logp, 0))
    T5c, b5c = M.bcts(Ens_oof, yL, C)
    P5_te = lsm(lsm(np.mean(P5_te_members, 0)) / T5c + b5c)

    # ---- concatenated features (alpha-TIM requires these)
    catL = np.hstack([XL[b] for b in BBS])
    catT = np.hstack([Xte[b] for b in BBS])

    # ---- output collections
    recs = {
        "scenario": [], "draw": [], "n": [], "uniq": [], "pi_true": [],
        "P3": [], "P4": [], "P5": [], "CC": [],
        "P5map_a1": [], "P5map_a5": [], "P5map_a20": [], "P5map_a50": [],
        "A3": [], "LRpca": [], "T1": [],
        "it_P3": [], "hit_P3": [], "it_P4": [], "hit_P4": [],
        "it_P5": [], "hit_P5": [], "it_LRpca": [], "hit_LRpca": [],
        "LRpca_C": [],
    }
    diffs_det = []
    diffs_T1 = []
    tim = {}

    def tick(name, t):
        tim[name] = tim.get(name, 0) + time.time() - t

    def evalpool(idx, scen, draw):
        y = yte[idx]
        n = len(idx)
        pi_true = norm_prior(np.bincount(y, minlength=C) / n)
        L = Ens_te[idx]
        hard = L.argmax(1)
        Lcal4 = lsm(L / T4 + b4)
        uniq = len(np.unique(idx)) / n

        t = time.time()
        pi_P3, it_P3, hit_P3 = em_count(L, C)
        pi_P4, it_P4, hit_P4 = em_count(Lcal4, C)
        pi_P5, it_P5, hit_P5 = em_count(P5_te[idx], C)
        tick("P", t)

        pi_CC = norm_prior(np.bincount(hard, minlength=C) / n)
        pi_P5map_a1 = em_prior(P5_te[idx], C, map_a=1)
        pi_P5map_a5 = em_prior(P5_te[idx], C, map_a=5)
        pi_P5map_a20 = em_prior(P5_te[idx], C, map_a=20)
        pi_P5map_a50 = em_prior(P5_te[idx], C, map_a=50)

        t = time.time()
        pr = {b: M.pca_proj(XL[b], Xte[b][idx], 32) for b in BBS}
        ZL = np.hstack([pr[b][0] for b in BBS])
        ZP = np.hstack([pr[b][1] for b in BBS])
        pi_A3 = M.gmm_em(ZL, yL, ZP, C, "fixed")[0]
        tick("A3", t)

        t = time.time()
        best = (np.inf, None, None)
        for c in CGRID:
            oof = np.zeros((len(yL), C))
            for a_, h_ in folds:
                f = fit_C(ZL[a_], yL[a_], c)
                oof[h_] = f(ZL[h_])
            nll = -np.log(oof[np.arange(len(yL)), yL] + EPS).mean()
            if nll < best[0]:
                best = (nll, c, oof)
        Loof = lsm(np.log(best[2] + EPS))
        Tl, bl = M.bcts(Loof, yL, C)
        Lpool = lsm(lsm(np.log(fit_C(ZL, yL, best[1])(ZP) + EPS)) / Tl + bl)
        pi_LRpca, it_LRpca, hit_LRpca = em_count(Lpool, C)
        tick("LRpca", t)

        t = time.time()
        if seed >= 35:
            pi_T1, _ = M.alpha_tim(catL, yL, catT[idx], C)
        else:
            pi_T1 = np.full(C, np.nan)
        tick("T1", t)

        # ---- consistency checks (when reference rows CSV is available)
        if rows_ref is not None:
            for name, pi_hat in (("P3", pi_P3), ("P4", pi_P4), ("P5", pi_P5), ("A3", pi_A3)):
                l1 = np.abs(pi_hat - pi_true).sum()
                ref = ref_l1(scen, draw, name)
                diffs_det.append((abs(l1 - ref), name, scen, draw, l1, ref))

            if seed >= 35:
                l1_t1 = np.abs(pi_T1 - pi_true).sum()
                ref_t1 = ref_l1(scen, draw, "T1")
                diffs_T1.append((abs(l1_t1 - ref_t1), "T1", scen, draw, l1_t1, ref_t1))

        # ---- append records
        recs["scenario"].append(scen)
        recs["draw"].append(draw)
        recs["n"].append(n)
        recs["uniq"].append(uniq)
        recs["pi_true"].append(pi_true)
        recs["P3"].append(pi_P3)
        recs["P4"].append(pi_P4)
        recs["P5"].append(pi_P5)
        recs["CC"].append(pi_CC)
        recs["P5map_a1"].append(pi_P5map_a1)
        recs["P5map_a5"].append(pi_P5map_a5)
        recs["P5map_a20"].append(pi_P5map_a20)
        recs["P5map_a50"].append(pi_P5map_a50)
        recs["A3"].append(pi_A3)
        recs["LRpca"].append(pi_LRpca)
        recs["T1"].append(pi_T1)
        recs["it_P3"].append(it_P3)
        recs["hit_P3"].append(hit_P3)
        recs["it_P4"].append(it_P4)
        recs["hit_P4"].append(hit_P4)
        recs["it_P5"].append(it_P5)
        recs["hit_P5"].append(hit_P5)
        recs["it_LRpca"].append(it_LRpca)
        recs["hit_LRpca"].append(hit_LRpca)
        recs["LRpca_C"].append(best[1])

    # ---- pool construction, identical to run_confirm.py
    evalpool(np.arange(len(yte)), "S0", 0)
    nd = 1 if smoke else NDRAW
    for a, tag in ((1.0, "S1a1"), (0.3, "S1a0.3")):
        for d in range(nd):
            gg = np.random.default_rng(10000 * seed + 100 * d + (0 if a == 1.0 else 1))
            pi = gg.dirichlet(a * np.ones(C))
            cnt = gg.multinomial(NPOOL, pi)
            idx = np.concatenate(
                [gg.choice(np.where(yte == c)[0], k, replace=True) for c, k in enumerate(cnt) if k > 0]
            )
            evalpool(idx, tag, d)

    # ---- final differences
    if diffs_det:
        maxdiff_det = max(d[0] for d in diffs_det)
        det_max = max(diffs_det, key=lambda x: x[0])
    else:
        maxdiff_det = 0.0
        det_max = None

    if diffs_T1:
        maxdiff_T1 = max(d[0] for d in diffs_T1)
        t1_max = max(diffs_T1, key=lambda x: x[0])
    else:
        maxdiff_T1 = 0.0
        t1_max = None

    if smoke:
        pis_dir = config.REVISION_SMOKE_DIR / "per_pool_priors"
        extra_dir = config.REVISION_SMOKE_DIR / "extra"
    else:
        pis_dir = config.REVISION_PIS_DIR
        extra_dir = config.REVISION_EXTRA_DIR
    pis_dir.mkdir(parents=True, exist_ok=True)
    extra_dir.mkdir(parents=True, exist_ok=True)

    scenario_arr = np.array(recs["scenario"], dtype="U8")
    draw_arr = np.array(recs["draw"], dtype=int)
    n_arr = np.array(recs["n"], dtype=int)
    uniq_arr = np.array(recs["uniq"], dtype=float)
    pi_true_arr = np.stack(recs["pi_true"])
    P3_arr = np.stack(recs["P3"])
    P4_arr = np.stack(recs["P4"])
    P5_arr = np.stack(recs["P5"])
    CC_arr = np.stack(recs["CC"])
    P5map_a1_arr = np.stack(recs["P5map_a1"])
    P5map_a5_arr = np.stack(recs["P5map_a5"])
    P5map_a20_arr = np.stack(recs["P5map_a20"])
    P5map_a50_arr = np.stack(recs["P5map_a50"])
    A3_arr = np.stack(recs["A3"])
    LRpca_arr = np.stack(recs["LRpca"])
    T1_arr = np.stack(recs["T1"])

    np.savez_compressed(
        pis_dir / f"r_{task}_K{K}_s{seed}.npz",
        scenario=scenario_arr,
        draw=draw_arr,
        n=n_arr,
        uniq=uniq_arr,
        pi_true=pi_true_arr,
        P3=P3_arr,
        P4=P4_arr,
        P5=P5_arr,
        CC=CC_arr,
        P5map_a1=P5map_a1_arr,
        P5map_a5=P5map_a5_arr,
        P5map_a20=P5map_a20_arr,
        P5map_a50=P5map_a50_arr,
        A3=A3_arr,
        LRpca=LRpca_arr,
        T1=T1_arr,
        it_P3=np.array(recs["it_P3"], dtype=int),
        hit_P3=np.array(recs["hit_P3"], dtype=bool),
        it_P4=np.array(recs["it_P4"], dtype=int),
        hit_P4=np.array(recs["hit_P4"], dtype=bool),
        it_P5=np.array(recs["it_P5"], dtype=int),
        hit_P5=np.array(recs["hit_P5"], dtype=bool),
        it_LRpca=np.array(recs["it_LRpca"], dtype=int),
        hit_LRpca=np.array(recs["hit_LRpca"], dtype=bool),
        LRpca_C=np.array(recs["LRpca_C"]),
    )

    sec = time.time() - t0
    extra_row = {
        "task": task,
        "K": K,
        "seed": seed,
        "sec": sec,
        "maxdiff_det": maxdiff_det,
        "maxdiff_T1": maxdiff_T1,
        "t_P": tim.get("P", 0.0),
        "t_A3": tim.get("A3", 0.0),
        "t_LRpca": tim.get("LRpca", 0.0),
        "t_T1": tim.get("T1", 0.0),
    }
    pd.DataFrame([extra_row]).to_csv(
        extra_dir / f"extra_{task}_K{K}_s{seed}.csv",
        index=False,
    )

    print(task, K, seed, f"{sec:.0f}s", flush=True)

    if maxdiff_det > 1e-9 or maxdiff_T1 > 1e-6:
        msg = (
            f"Consistency check failed: maxdiff_det={maxdiff_det:.12g} (tol 1e-9), "
            f"maxdiff_T1={maxdiff_T1:.12g} (tol 1e-6). "
        )
        if det_max is not None:
            msg += f"det_max={det_max} "
        if t1_max is not None:
            msg += f"t1_max={t1_max}"
        raise AssertionError(msg)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), smoke="--smoke" in sys.argv)
