"""Confirmation run (frozen protocol): 39 estimators across held-out seeds 35-64.

Usage:
    python -m experiments.run_confirm <task> <K> <seed> [--smoke]
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import torch; torch.set_num_threads(1)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments import config
    from experiments import methods as M
    from experiments.methods import lsm, norm_prior, em_prior
else:
    from . import config
    from . import methods as M
    from .methods import lsm, norm_prior, em_prior

FEATS = config.FEATS_DIR
BBS = ("dinov2", "clip", "biomedclip"); CGRID = [0.01, 0.1, 1, 10]; EPS = 1e-12
NPOOL = 500; NDRAW = 20


def kshot(y, K, rng):
    idx = []
    for c in np.unique(y):
        p = rng.permutation(np.where(y == c)[0]); idx.append(p[:K])
    return np.concatenate(idx)


def fit_val(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr); best = (-1, None, None)
    for c in CGRID:
        clf = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(Xtr), ytr)
        a = (clf.predict(sc.transform(Xva)) == yva).mean()
        if a > best[0]: best = (a, clf, c)
    clf = best[1]
    return (lambda X: clf.predict_proba(sc.transform(X))), best[2]


def fit_C(X, y, c):
    sc = StandardScaler().fit(X); clf = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))


def metrics(Lbase, y, pi_hat, pi_true, C):
    Lc = lsm(Lbase + np.log(pi_hat * C)[None]) if pi_hat is not None else lsm(Lbase)
    pred = Lc.argmax(1); n = len(y); e = 1.0 / (2 * n)
    if pi_hat is None: l1 = ae = kld = np.nan
    else:
        l1 = np.abs(pi_hat - pi_true).sum(); ae = l1 / C
        ps, qs = (pi_true + e) / (1 + e * C), (pi_hat + e) / (1 + e * C); kld = (ps * np.log(ps / qs)).sum()
    return dict(l1=l1, ae=ae, kld=kld, acc=(pred == y).mean() * 100, bacc=balanced_accuracy_score(y, pred) * 100,
                nll=-Lc[np.arange(n), y].mean())


def run(task, K, seed, smoke=False):
    assert 35 <= seed <= 64, "confirmation seeds 35-64"
    t0 = time.time()
    Z = {b: dict(np.load(FEATS / f"{task}mnist_{b}.npz")) for b in BBS}
    TXT = {b: np.load(FEATS / f"{task}mnist_{b}_text.npy") for b in ("clip", "biomedclip")}
    ytr_all, yva_all, yte = Z["dinov2"]["y_train"], Z["dinov2"]["y_val"], Z["dinov2"]["y_test"]
    C = len(np.unique(ytr_all)); pi_trainfreq = np.bincount(ytr_all, minlength=C) / len(ytr_all)
    rng = np.random.default_rng(seed); tr = kshot(ytr_all, K, rng); va = kshot(yva_all, K, rng)
    ytr, yva = ytr_all[tr], yva_all[va]
    Xtr = {b: Z[b]["X_train"][tr] for b in BBS}; Xva = {b: Z[b]["X_val"][va] for b in BBS}; Xte = {b: Z[b]["X_test"] for b in BBS}
    yL = np.concatenate([ytr, yva]); XL = {b: np.vstack([Xtr[b], Xva[b]]) for b in BBS}
    # ---- main ensemble
    heads, Cs = {}, {}
    for b in BBS: heads[b], Cs[b] = fit_val(Xtr[b], ytr, Xva[b], yva)
    Pte = np.stack([heads[b](Xte[b]) for b in BBS]); Lte = np.log(Pte + EPS); Ens_te = lsm(Lte.mean(0))
    Pva = np.stack([heads[b](Xva[b]) for b in BBS]); Ens_va = lsm(np.log(Pva + EPS).mean(0))
    T4, b4 = M.bcts(Ens_va, yva, C)
    ProbAvg_te = np.log(Pte.mean(0) + EPS)
    # ---- 2-fold swap cross-fit on L (order: val part, train part -> reorder to yL order = [train; val])
    swap = {b: fit_C(Xva[b], yva, Cs[b]) for b in BBS}
    Ptr_sw = np.stack([swap[b](Xtr[b]) for b in BBS])
    Lcf = lsm(np.concatenate([np.log(Ptr_sw + EPS).mean(0), np.log(Pva + EPS).mean(0)], 0))  # aligned with yL
    Pcf = np.exp(Lcf); predcf = Lcf.argmax(1)
    recall = np.array([(predcf[yL == c] == c).mean() for c in range(C)])
    # ---- P5 strengthened: C by CV-NLL on L, cross-fitted BCTS
    nfold = int(max(2, min(5, np.bincount(yL).min())))
    skf = StratifiedKFold(nfold, shuffle=True, random_state=seed); folds = list(skf.split(XL["dinov2"], yL))
    oof_logp = []; P5_te_members = []
    for b in BBS:
        best = (np.inf, None, None)
        for c in CGRID:
            oof = np.zeros((len(yL), C))
            for a_, h_ in folds:
                f = fit_C(XL[b][a_], yL[a_], c); oof[h_] = f(XL[b][h_])
            nll = -np.log(oof[np.arange(len(yL)), yL] + EPS).mean()
            if nll < best[0]: best = (nll, c, oof)
        oof_logp.append(np.log(best[2] + EPS)); P5_te_members.append(np.log(fit_C(XL[b], yL, best[1])(Xte[b]) + EPS))
    Ens_oof = lsm(np.mean(oof_logp, 0)); T5c, b5c = M.bcts(Ens_oof, yL, C)
    P5_te = lsm(lsm(np.mean(P5_te_members, 0)) / T5c + b5c)
    # ---- zero-shot heads
    ZS = lsm(np.mean([lsm(100 * Xte[b] @ TXT[b].T) for b in ("clip", "biomedclip")], 0))
    # ---- concatenated features, RFF
    catL = np.hstack([XL[b] for b in BBS]); catT = np.hstack([Xte[b] for b in BBS])
    dd = np.sqrt(np.maximum(((catL[:, None] - catL[None]) ** 2).sum(2), 0)); sig = np.median(dd[np.triu_indices(len(catL), 1)])
    g = np.random.default_rng(9_000_000 + 1000 * seed + K)
    Om = g.normal(0, 1.0 / sig, (catL.shape[1], 2000)); bR = g.uniform(0, 2 * np.pi, 2000)
    rffL = M.rff(catL, Om, bR); rffT = M.rff(catT, Om, bR)
    # TransCLIP initial logits per encoder (on full test; sliced per pool)
    protos_dino = np.stack([Xtr["dinov2"][ytr == c].mean(0) for c in range(C)]); protos_dino /= np.linalg.norm(protos_dino, axis=1, keepdims=True)
    yhat_full = {"dinov2": 100 * Xte["dinov2"] @ protos_dino.T, "clip": 100 * Xte["clip"] @ TXT["clip"].T,
                 "biomedclip": 100 * Xte["biomedclip"] @ TXT["biomedclip"].T}
    # descriptive error correlation on test set
    hp = Pte.argmax(2); err = (hp != yte[None]).astype(float); cs = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        cc = []
        for c in range(C):
            m = yte == c; a, b2 = err[i][m], err[j][m]
            if a.std() > 0 and b2.std() > 0: cc.append(np.corrcoef(a, b2)[0, 1])
        if cc: cs.append(np.mean(cc))
    extra = dict(task=task, K=K, seed=seed, err_corr=np.mean(cs), err_rate=err.mean(),
                 pair_joint_err=np.mean([(err[i] * err[j]).mean() for i, j in ((0, 1), (0, 2), (1, 2))]),
                 C_dino=Cs["dinov2"], C_clip=Cs["clip"], C_bmc=Cs["biomedclip"], nfold_p5=nfold)
    rows = []; tim = {}

    def tick(name, t):
        tim[name] = tim.get(name, 0) + time.time() - t

    def evalpool(idx, scen, draw):
        y = yte[idx]; n = len(idx); pi_true = norm_prior(np.bincount(y, minlength=C) / n)
        L = Ens_te[idx]; P = np.exp(L); Lm = Lte[:, idx]; hard = L.argmax(1)
        Lcal4 = lsm(L / T4 + b4)
        est = {}; own = {}
        t = time.time()
        est["P0"] = None; est["Oracle"] = pi_true; est["TrainFreq"] = norm_prior(pi_trainfreq)
        est["P1"] = norm_prior(np.bincount(hard, minlength=C) / n); est["P2"] = norm_prior(P.mean(0))
        est["P3"] = em_prior(L, C); est["P4"] = em_prior(Lcal4, C); est["P5"] = em_prior(P5_te[idx], C)
        est["P6"] = em_prior(ProbAvg_te[idx], C)
        est["P7"], _ = M.acc_hard(predcf, yL, hard, C); est["P8"] = M.pacc(Pcf, yL, P, C)
        tick("post_fast", t); t = time.time()
        est["P9"] = M.kdey_ml(Pcf, yL, P, C); tick("kdey", t); t = time.time()
        est["P10"] = M.ovr(M.hdy_bin, Pcf, yL, P, C); est["P11"] = M.ovr(M.dys_bin, Pcf, yL, P, C); tick("hdy_dys", t); t = time.time()
        est["P12"] = norm_prior(np.mean([em_prior(lsm(Lm[k]), C) for k in range(3)], 0))
        est["P13"] = em_prior(L, C, map_a=0.1 * n / C)
        est["P14"] = M.bayes_acc(predcf, yL, hard, C, np.random.default_rng(7_000_000 + 1000 * seed + draw + (0 if scen != "S1a0.3" else 500)))
        tick("bayes", t); t = time.time()
        est["P15"] = M.leip(np.exp(Lcal4), recall, C)
        est["T5"] = em_prior(ZS[idx], C)
        # C3 AgreeT-EM
        hm = Pte[:, idx].argmax(2); ahat = np.mean([(hm[i] == hm[j]).mean() for i, j in ((0, 1), (0, 2), (1, 2))])
        lo, hi = np.log(1e-2), np.log(1e3)
        for _ in range(60):
            mid = (lo + hi) / 2; mc = np.exp(lsm(L / np.exp(mid))).max(1).mean()
            if mc > ahat: lo = mid
            else: hi = mid
        est["C3"] = em_prior(lsm(L / np.exp((lo + hi) / 2)), C)
        tick("misc", t); t = time.time()
        # feature space
        est["F1"] = M.dfm(catL, yL, catT[idx], C); est["F2"] = M.dfm(rffL, yL, rffT[idx], C); tick("dfm", t); t = time.time()
        bv = [M.bavardage(XL[b], yL, Xte[b][idx], C) for b in BBS]
        est["F3"] = norm_prior(np.mean([v[0] for v in bv], 0)); tick("bavardage", t); t = time.time()
        pdl = [M.paddle(XL[b], yL, Xte[b][idx], C) for b in BBS]
        est["F4"] = norm_prior(np.mean([v[0] for v in pdl], 0)); tick("paddle", t); t = time.time()
        # transductive
        est["T1"], qT1 = M.alpha_tim(catL, yL, catT[idx], C); own["T1own"] = (np.log(qT1 + EPS), est["T1"]); tick("alpha_tim", t); t = time.time()
        zs = [M.transclip_fs(Xtr[b], ytr, Xva[b], yva, Xte[b][idx], C, yhat_full[b][idx]) for b in BBS]
        LT2 = lsm(np.mean([np.log(z + EPS) for z in zs], 0)); est["T2"] = norm_prior(np.exp(LT2).mean(0))
        own["T2own"] = (LT2, est["T2"]); tick("transclip", t); t = time.time()
        # CovEM and ablations (A3 = LDA-EM)
        cc_out = {}
        for d in (32, 16, 64):
            pr = {b: M.pca_proj(XL[b], Xte[b][idx], d) for b in BBS}
            ZL = np.hstack([pr[b][0] for b in BBS]); ZP = np.hstack([pr[b][1] for b in BBS])
            blocks = [np.arange(i * d, (i + 1) * d) for i in range(3)]
            pi_c, r_c, Sig = M.gmm_em(ZL, yL, ZP, C, "full")
            if d == 32:
                est["CovEM"] = pi_c; own["CovEMown"] = (np.log(r_c + EPS), pi_c)
                if scen == "S0": cc_out["cc_top1"], cc_out["cc_top3"] = M.canon_corr(Sig, blocks)
                est["A1"] = M.gmm_em(ZL, yL, ZP, C, "block", blocks=blocks)[0]
                est["A2"] = norm_prior(np.mean([M.gmm_em(pr[b][0], yL, pr[b][1], C, "full")[0] for b in BBS], 0))
                est["A3"] = M.gmm_em(ZL, yL, ZP, C, "fixed")[0]
            else:
                est[f"CovEM_d{d}"] = pi_c
        tick("covem", t)
        own["F3own"] = (lsm(np.mean([np.log(v[1] + EPS) for v in bv], 0)), est["F3"])
        own["F4own"] = (lsm(np.mean([np.log(v[1] + EPS) for v in pdl], 0)), est["F4"])
        for name, ph in est.items():
            r = metrics(L, y, ph, pi_true, C); r.update(task=task, K=K, seed=seed, scenario=scen, draw=draw, method=name, n=n); rows.append(r)
        for name, base in (("P4cal", Lcal4), ("P5cal", P5_te[idx])):
            r = metrics(base, y, est[name[:2]], pi_true, C); r.update(task=task, K=K, seed=seed, scenario=scen, draw=draw, method=name, n=n); rows.append(r)
        for name, (lp, ph) in own.items():
            r = metrics(lp, y, None, pi_true, C); l1 = np.abs(ph - pi_true).sum(); r.update(l1=l1, ae=l1 / C)
            r.update(task=task, K=K, seed=seed, scenario=scen, draw=draw, method=name, n=n); rows.append(r)
        if cc_out: extra.update(cc_out)

    evalpool(np.arange(len(yte)), "S0", 0)
    nd = 1 if smoke else NDRAW
    for a, tag in ((1.0, "S1a1"), (0.3, "S1a0.3")):
        for d in range(nd):
            gg = np.random.default_rng(10000 * seed + 100 * d + (0 if a == 1.0 else 1))
            pi = gg.dirichlet(a * np.ones(C)); cnt = gg.multinomial(NPOOL, pi)
            idx = np.concatenate([gg.choice(np.where(yte == c)[0], k, replace=True) for c, k in enumerate(cnt) if k > 0])
            evalpool(idx, tag, d)
    extra["sec"] = time.time() - t0; extra.update({f"t_{k}": v for k, v in tim.items()})
    od = config.CONFIRM_SMOKE_DIR if smoke else config.CONFIRM_ROWS_DIR
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(od / f"rows_{task}_K{K}_s{seed}.csv", index=False)
    pd.DataFrame([extra]).to_csv(od / f"extra_{task}_K{K}_s{seed}.csv", index=False)
    print(task, K, seed, f"{extra['sec']:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), smoke="--smoke" in sys.argv)
