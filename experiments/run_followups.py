"""Supplementary follow-up experiments E1-E6 (frozen protocol), held-out seeds 35-64.

Covers:
- E1: QuaPy 0.2.4 verification of quantification baselines (ACC, PACC, KDEy-ML, EMQ, HDy, DyS).
- E2: Binary artificial prevalence protocol (APP) on PneumoniaMNIST and BreastMNIST.
- E3: Prior-extremeness binning (analyzed in analyze_followups.py).
- E4: LDA-EM ablations (PCA dimension, single encoder, covariance structure, inductive PCA).
- E5: Calibration (ECE / classwise ECE) and K in {5, 10, 20} scaling.
- E6: Equal-budget downstream comparison (P5cal+A3, A3own, T1own, P5cal, A3).

Usage:
    python -m experiments.run_followups <task> <K> <seed> [--smoke]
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
    from experiments.methods import lsm, norm_prior, em_prior
else:
    from . import config
    from . import methods as M
    from .methods import lsm, norm_prior, em_prior

try:
    import quapy.method.aggregative as QA
    import quapy.functional as QF
except Exception:
    QA = QF = None

FEATS = config.FEATS_DIR
OUT = config.FOLLOWUP_DIR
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


def onehot(y, C):
    return np.eye(C)[y]


def fixed_em(LL, C, iters=200, tol=1e-6):
    pi = np.ones(C) / C
    for _ in range(iters):
        r = np.exp(lsm(np.log(pi)[None] + LL))
        new = norm_prior(r.mean(0))
        done = np.abs(new - pi).sum() < tol
        pi = new
        if done:
            break
    r = np.exp(lsm(np.log(pi)[None] + LL))
    return pi, r


def lda_fixed(ZL, yL, ZP, C, cov="lw", SigA3=None):
    RL = onehot(yL, C)
    nL = len(ZL)
    mu = (RL.T @ ZL) / RL.sum(0)[:, None]
    EL = ZL - mu[yL]
    S = EL.T @ EL / nL
    p = S.shape[0]

    if cov == "lw":
        Sig = M._lw_cov(S, EL)
    elif cov == "emp":
        Sig = S + 1e-6 * np.trace(S) / p * np.eye(p)
    elif cov == "diag":
        if SigA3 is None:
            Sig = np.diag(np.diag(M._lw_cov(S, EL)))
        else:
            Sig = np.diag(np.diag(SigA3))
    else:
        raise ValueError(f"unknown cov={cov}")

    LL = M._loggauss(ZP, mu, Sig)
    return fixed_em(LL, C)[0]


def qda_pi(ZL, yL, ZP, C):
    RL = onehot(yL, C)
    nL = len(ZL)
    mu = (RL.T @ ZL) / RL.sum(0)[:, None]
    LL = np.zeros((len(ZP), C))

    for c in range(C):
        m = yL == c
        Ec = ZL[m] - mu[c]
        nc = max(int(m.sum()), 1)
        Sc = Ec.T @ Ec / nc
        Sig = M._lw_cov(Sc, Ec)

        sign, logdet = np.linalg.slogdet(Sig)
        if (not np.isfinite(logdet)) or sign <= 0:
            Sig = Sig + 1e-8 * np.trace(Sig) / Sig.shape[0] * np.eye(Sig.shape[0])
            sign, logdet = np.linalg.slogdet(Sig)

        ll = M._loggauss(ZP, mu[c : c + 1], Sig).ravel() - 0.5 * logdet
        LL[:, c] = ll

    return fixed_em(LL, C)[0]


def top_ece_prob(P, y, bins=15):
    n = len(y)
    conf = P.max(1)
    pred = P.argmax(1)
    acc = pred == y
    idx = np.minimum(bins - 1, np.floor(conf * bins).astype(int))
    ece = 0.0
    for b in range(bins):
        m = idx == b
        nb = int(m.sum())
        if nb > 0:
            ece += (nb / n) * abs(acc[m].mean() - conf[m].mean())
    return ece


def classwise_ece_prob(P, y, bins=15):
    n = len(y)
    C = P.shape[1]
    eces = []
    for c in range(C):
        p = P[:, c]
        tgt = y == c
        idx = np.minimum(bins - 1, np.floor(p * bins).astype(int))
        e = 0.0
        for b in range(bins):
            m = idx == b
            nb = int(m.sum())
            if nb > 0:
                e += (nb / n) * abs(tgt[m].mean() - p[m].mean())
        eces.append(e)
    return float(np.mean(eces))


def run(task, K, seed, smoke=False):
    assert 35 <= seed <= 64, "confirmation seeds 35-64"
    assert K in {5, 10, 20}, "K must be 5, 10 or 20"
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    Z = {b: dict(np.load(FEATS / f"{task}mnist_{b}.npz")) for b in BBS}
    ytr_all, yva_all, yte = Z["dinov2"]["y_train"], Z["dinov2"]["y_val"], Z["dinov2"]["y_test"]
    C = len(np.unique(ytr_all))
    pi_trainfreq = np.bincount(ytr_all, minlength=C) / len(ytr_all)

    rng = np.random.default_rng(seed)
    tr = kshot(ytr_all, K, rng)
    va = kshot(yva_all, K, rng)
    ytr, yva = ytr_all[tr], yva_all[va]
    Xtr = {b: Z[b]["X_train"][tr] for b in BBS}
    Xva = {b: Z[b]["X_val"][va] for b in BBS}
    Xte = {b: Z[b]["X_test"] for b in BBS}
    yL = np.concatenate([ytr, yva])
    XL = {b: np.vstack([Xtr[b], Xva[b]]) for b in BBS}

    # main ensemble
    heads, Cs = {}, {}
    for b in BBS:
        heads[b], Cs[b] = fit_val(Xtr[b], ytr, Xva[b], yva)

    Pte = np.stack([heads[b](Xte[b]) for b in BBS])
    Lte = np.log(Pte + EPS)
    Ens_te = lsm(Lte.mean(0))

    Pva = np.stack([heads[b](Xva[b]) for b in BBS])
    Ens_va = lsm(np.log(Pva + EPS).mean(0))
    T4, b4 = M.bcts(Ens_va, yva, C)

    # 2-fold swap cross-fit on L
    swap = {b: fit_C(Xva[b], yva, Cs[b]) for b in BBS}
    Ptr_sw = np.stack([swap[b](Xtr[b]) for b in BBS])
    Lcf = lsm(np.concatenate([np.log(Ptr_sw + EPS).mean(0), np.log(Pva + EPS).mean(0)], 0))
    Pcf = np.exp(Lcf)
    predcf = Lcf.argmax(1)
    recall = np.array([(predcf[yL == c] == c).mean() for c in range(C)])

    # P5 strengthened: C by CV-NLL on L, cross-fitted BCTS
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

    rows = []
    pi_records = []
    tim = {}

    def tick(name, t):
        tim[name] = tim.get(name, 0) + time.time() - t

    def compute_quapy(scen, draw, P, hard):
        out = {}

        def safe_qa(name, fn):
            try:
                pi = fn()
                out[name] = norm_prior(pi)
            except Exception as e:
                out[name] = np.full(C, np.nan)
                with open(OUT / "errors.log", "a") as f:
                    f.write(f"{task},{K},{seed},{scen},{draw},{name},{e}\n")

        def dummy(c):
            return LogisticRegression(max_iter=1000).fit(np.eye(c), np.arange(c))

        qc = dummy(C)
        qbin = dummy(2)

        def acc_fn():
            q = QA.ACC(qc, fit_classifier=False, solver="minimize")
            q.aggregation_fit(predcf, yL)
            return q.aggregate(hard)

        def pacc_fn():
            q = QA.PACC(qc, fit_classifier=False, solver="minimize")
            q.aggregation_fit(Pcf, yL)
            return q.aggregate(P)

        def kdey_fn():
            q = QA.KDEyML(qc, fit_classifier=False, bandwidth=0.1)
            q.aggregation_fit(Pcf, yL)
            return q.aggregate(P)

        def emq_fn():
            return QA.EMQ.EM(np.bincount(yL, minlength=C) / len(yL), P, 1e-4)[0]

        def hdy_ovr_fn():
            arr = []
            for c in range(C):
                q = QA.HDy(qbin, fit_classifier=False)
                q.aggregation_fit(np.stack([1 - Pcf[:, c], Pcf[:, c]], 1), (yL == c).astype(int))
                arr.append(q.aggregate(np.stack([1 - P[:, c], P[:, c]], 1))[1])
            return QF.normalize_prevalence(np.array(arr))

        def dys_ovr_fn():
            arr = []
            for c in range(C):
                q = QA.DyS(qbin, fit_classifier=False, n_bins=8)
                q.aggregation_fit(np.stack([1 - Pcf[:, c], Pcf[:, c]], 1), (yL == c).astype(int))
                arr.append(q.aggregate(np.stack([1 - P[:, c], P[:, c]], 1))[1])
            return QF.normalize_prevalence(np.array(arr))

        safe_qa("Q_ACC", acc_fn)
        safe_qa("Q_PACC", pacc_fn)
        safe_qa("Q_KDEy", kdey_fn)
        safe_qa("Q_EMQ", emq_fn)
        safe_qa("Q_HDy", hdy_ovr_fn)
        safe_qa("Q_DyS", dys_ovr_fn)

        if C == 2:
            def hdy_bin_fn():
                q = QA.HDy(qbin, fit_classifier=False)
                q.aggregation_fit(Pcf, yL)
                return q.aggregate(P)

            def dys_bin_fn():
                q = QA.DyS(qbin, fit_classifier=False, n_bins=8)
                q.aggregation_fit(Pcf, yL)
                return q.aggregate(P)

            safe_qa("Q_HDy_bin", hdy_bin_fn)
            safe_qa("Q_DyS_bin", dys_bin_fn)

        return out

    def evalpool(idx, scen, draw, app_p=None):
        nonlocal rows, pi_records
        y = yte[idx]
        n = len(y)
        pi_true = norm_prior(np.bincount(y, minlength=C) / n)
        L = Ens_te[idx]
        P = np.exp(L)
        hard = L.argmax(1)
        Lcal4 = lsm(L / T4 + b4)
        est = {}

        t = time.time()
        est["P0"] = None
        est["Oracle"] = pi_true
        est["P3"] = em_prior(L, C)
        est["P4"] = em_prior(Lcal4, C)
        est["P5"] = em_prior(P5_te[idx], C)
        tick("post_fast", t)

        t = time.time()
        pr = {b: M.pca_proj(XL[b], Xte[b][idx], 32) for b in BBS}
        ZL = np.hstack([pr[b][0] for b in BBS])
        ZP = np.hstack([pr[b][1] for b in BBS])
        piA3, rA3, SigA3 = M.gmm_em(ZL, yL, ZP, C, "fixed")
        muA3 = (onehot(yL, C).T @ ZL) / onehot(yL, C).sum(0)[:, None]
        est["A3"] = piA3

        # self-check lda_fixed vs gmm_em fixed on main d=32
        _pi_lda_check = lda_fixed(ZL, yL, ZP, C, "lw")
        assert np.max(np.abs(_pi_lda_check - piA3)) < 1e-10, "lda_fixed mismatch with gmm_em fixed"
        tick("a3", t)

        # Baselines only for K=5,10 and S0/S1a1/APP
        if K in (5, 10) and scen in ("S0", "S1a1", "APP"):
            t = time.time()
            est["P7"], _ = M.acc_hard(predcf, yL, hard, C)
            est["P8"] = M.pacc(Pcf, yL, P, C)
            est["P9"] = M.kdey_ml(Pcf, yL, P, C)
            if scen in ("S0", "S1a1"):
                est["P10"] = M.ovr(M.hdy_bin, Pcf, yL, P, C)
                est["P11"] = M.ovr(M.dys_bin, Pcf, yL, P, C)
            tick("baselines", t)

        # E4 ablations only for K=5,10 and S0/S1a1
        if K in (5, 10) and scen in ("S0", "S1a1"):
            t = time.time()
            for d in (8, 16, 64):
                pr_d = {b: M.pca_proj(XL[b], Xte[b][idx], d) for b in BBS}
                ZL_d = np.hstack([pr_d[b][0] for b in BBS])
                ZP_d = np.hstack([pr_d[b][1] for b in BBS])
                est[f"A3_d{d}"] = M.gmm_em(ZL_d, yL, ZP_d, C, "fixed")[0]

            for b, name in zip(BBS, ("A3_dino", "A3_clip", "A3_bmc")):
                est[name] = M.gmm_em(pr[b][0], yL, pr[b][1], C, "fixed")[0]

            est["A3_emp"] = lda_fixed(ZL, yL, ZP, C, "emp")
            est["A3_diag"] = lda_fixed(ZL, yL, ZP, C, "diag", SigA3=SigA3)
            est["A3_qda"] = qda_pi(ZL, yL, ZP, C)

            def pca_proj_L(XLb, XPb):
                m = XLb.mean(0)
                try:
                    _, _, Vt = np.linalg.svd(XLb - m, full_matrices=False)
                except np.linalg.LinAlgError:
                    import scipy.linalg
                    _, _, Vt = scipy.linalg.svd(XLb - m, full_matrices=False, lapack_driver="gesvd")
                d_eff = min(32, len(yL) - 1)
                return (XLb - m) @ Vt[:d_eff].T, (XPb - m) @ Vt[:d_eff].T

            prL = {b: pca_proj_L(XL[b], Xte[b][idx]) for b in BBS}
            ZL_L = np.hstack([prL[b][0] for b in BBS])
            ZP_L = np.hstack([prL[b][1] for b in BBS])
            est["A3_pcaL"] = lda_fixed(ZL_L, yL, ZP_L, C, "lw")
            tick("abla", t)

            # E1 QuaPy
            t = time.time()
            if QA is not None:
                for name, pi_q in compute_quapy(scen, draw, P, hard).items():
                    est[name] = pi_q
            tick("quapy", t)

        # Write rows for current pool
        for name, ph in est.items():
            r = metrics(L, y, ph, pi_true, C)
            r.update(
                task=task,
                K=K,
                seed=seed,
                scenario=scen,
                draw=draw,
                method=name,
                n=n,
                app_p=app_p if app_p is not None else np.nan,
            )
            rows.append(r)

        # E6 rows
        if K in (5, 10) and scen in ("S0", "S1a1"):
            r = metrics(P5_te[idx], y, piA3, pi_true, C)
            r.update(
                task=task,
                K=K,
                seed=seed,
                scenario=scen,
                draw=draw,
                method="P5cal+A3",
                n=n,
                app_p=app_p if app_p is not None else np.nan,
            )
            rows.append(r)

            r = metrics(np.log(rA3 + EPS), y, None, pi_true, C)
            l1 = np.abs(piA3 - pi_true).sum()
            r.update(l1=l1, ae=l1 / C)
            r.update(
                task=task,
                K=K,
                seed=seed,
                scenario=scen,
                draw=draw,
                method="A3own",
                n=n,
                app_p=app_p if app_p is not None else np.nan,
            )
            rows.append(r)

        # Export pi for S0/S1a1
        if scen in ("S0", "S1a1"):
            pi_records.append(
                dict(
                    scenario=scen,
                    draw=draw,
                    app_p=app_p if app_p is not None else np.nan,
                    pi_true=pi_true,
                    P3=est["P3"],
                    P5=est["P5"],
                    A3=est["A3"],
                )
            )

    # S0 official test pool
    evalpool(np.arange(len(yte)), "S0", 0)

    # S1 alpha=1
    nd = 1 if smoke else NDRAW
    for d in range(nd):
        gg = np.random.default_rng(10000 * seed + 100 * d + 0)
        pi = gg.dirichlet(np.ones(C))
        cnt = gg.multinomial(NPOOL, pi)
        idx = np.concatenate([gg.choice(np.where(yte == c)[0], k, replace=True) for c, k in enumerate(cnt) if k > 0])
        evalpool(idx, "S1a1", d)

    # E2 APP grid
    if task in ("pneumonia", "breast") and K in (5, 10):
        if smoke:
            js = [0, 18]
            reps_per_j = [0]
        else:
            js = list(range(19))
            reps_per_j = list(range(5))
        for j in js:
            for rep in reps_per_j:
                p = 0.05 * (j + 1)
                gg = np.random.default_rng(20_000_000 + 10_000 * seed + 100 * j + rep)
                k1 = int(round(500 * p))
                cnt = [500 - k1, k1]
                idx = np.concatenate([gg.choice(np.where(yte == c)[0], k, replace=True) for c, k in enumerate(cnt) if k > 0])
                evalpool(idx, "APP", rep, app_p=p)

    # E5 calibration on S0
    calib_dir = (config.FOLLOWUP_SMOKE_DIR / "calib") if smoke else config.FOLLOWUP_CALIB_DIR
    calib_dir.mkdir(parents=True, exist_ok=True)
    t_cal = time.time()
    pr_cal = {b: M.pca_proj(XL[b], Xte[b], 32) for b in BBS}
    ZL_cal = np.hstack([pr_cal[b][0] for b in BBS])
    ZP_cal = np.hstack([pr_cal[b][1] for b in BBS])
    piA3_cal, rA3_cal, SigA3_cal = M.gmm_em(ZL_cal, yL, ZP_cal, C, "fixed")
    muA3_cal = (onehot(yL, C).T @ ZL_cal) / onehot(yL, C).sum(0)[:, None]

    posteriors = {
        "LogAvg": Ens_te,
        "BCTS_val": lsm(Ens_te / T4 + b4),
        "P5cal": P5_te,
        "LDA_uniform": lsm(M._loggauss(ZP_cal, muA3_cal, SigA3_cal)),
        "LDA_pihat": np.log(rA3_cal + EPS),
    }

    cal_rows = []
    for post_name, Lp in posteriors.items():
        Ppost = np.exp(lsm(Lp))
        y = yte
        nll = -np.mean(lsm(Lp)[np.arange(len(y)), y])
        acc = (Ppost.argmax(1) == y).mean() * 100
        ece = top_ece_prob(Ppost, y)
        cw_ece = classwise_ece_prob(Ppost, y)
        cal_rows.append(
            dict(
                task=task,
                K=K,
                seed=seed,
                posterior=post_name,
                ece=ece,
                cw_ece=cw_ece,
                nll=nll,
                acc=acc,
            )
        )
    tick("calib", t_cal)

    # Consistency self-check against confirmation run
    check_maxdiff = np.nan
    if K in (5, 10):
        conf_path = config.CONFIRM_ROWS_DIR / f"rows_{task}_K{K}_s{seed}.csv"
        if conf_path.exists():
            conf_df = pd.read_csv(conf_path)
            our_df = pd.DataFrame(rows)
            maxdiff = 0.0
            for scen in ("S0", "S1a1"):
                sub_our = our_df[our_df["scenario"] == scen]
                sub_conf = conf_df[conf_df["scenario"] == scen]
                for method in ("P3", "P5", "A3"):
                    for draw in np.unique(sub_our["draw"]):
                        a = sub_our[(sub_our["draw"] == draw) & (sub_our["method"] == method)]
                        b = sub_conf[(sub_conf["draw"] == draw) & (sub_conf["method"] == method)]
                        if len(a) == 0 or len(b) == 0:
                            continue
                        maxdiff = max(maxdiff, abs(a.iloc[0]["l1"] - b.iloc[0]["l1"]))
                        maxdiff = max(maxdiff, abs(a.iloc[0]["nll"] - b.iloc[0]["nll"]))
            check_maxdiff = maxdiff

    # Write outputs
    rows_df = pd.DataFrame(rows)
    od = config.FOLLOWUP_SMOKE_DIR if smoke else config.FOLLOWUP_ROWS_DIR
    od.mkdir(parents=True, exist_ok=True)
    rows_df.to_csv(od / f"rows_{task}_K{K}_s{seed}.csv", index=False)

    extra = dict(task=task, K=K, seed=seed, sec=time.time() - t0, check_maxdiff=check_maxdiff)
    for k, v in tim.items():
        extra[f"t_{k}"] = v
    pd.DataFrame([extra]).to_csv(od / f"extra_{task}_K{K}_s{seed}.csv", index=False)

    pd.DataFrame(cal_rows).to_csv(calib_dir / f"calib_{task}_K{K}_s{seed}.csv", index=False)

    pis_dir = (config.FOLLOWUP_SMOKE_DIR / "pis") if smoke else config.FOLLOWUP_PIS_DIR
    pis_dir.mkdir(parents=True, exist_ok=True)
    if pi_records:
        scenario_arr = np.array([r["scenario"] for r in pi_records], dtype="U8")
        draw_arr = np.array([r["draw"] for r in pi_records])
        app_p_arr = np.array([r["app_p"] for r in pi_records], dtype=float)
        pi_true_arr = np.stack([r["pi_true"] for r in pi_records])
        P3_arr = np.stack([r["P3"] for r in pi_records])
        P5_arr = np.stack([r["P5"] for r in pi_records])
        A3_arr = np.stack([r["A3"] for r in pi_records])
        np.savez_compressed(
            pis_dir / f"pis_{task}_K{K}_s{seed}.npz",
            scenario=scenario_arr,
            draw=draw_arr,
            app_p=app_p_arr,
            pi_true=pi_true_arr,
            P3=P3_arr,
            P5=P5_arr,
            A3=A3_arr,
        )

    print(task, K, seed, f"{extra['sec']:.0f}s", flush=True)

    if check_maxdiff is not np.nan and check_maxdiff > 1e-9:
        raise AssertionError(
            f"Consistency self-check failed for {task} K={K} seed={seed}: "
            f"max l1/nll diff {check_maxdiff:.6e} > 1e-9"
        )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), smoke="--smoke" in sys.argv)
