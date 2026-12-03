"""Class-prior estimators (numpy/scipy/torch-CPU implementations).

External transductive / feature-space baselines ported faithfully from their official
implementations (for fair CPU benchmarking on identical features):
- BAVARDAGE: Hu et al., "Adaptive Dimension Reduction and Variational Inference for
  Transductive Few-Shot Classification", AISTATS 2023, official repo ``yhu01/BAVARDAGE``
  (``bavardage.py`` + ``vb_equi_iso.py``).
- PADDLE: Martin et al., "Towards Practical Few-Shot Query Sets: Transductive Minimum
  Description Length Inference", NeurIPS 2022, official repo ``SegoleneMartin/PADDLE``
  (``src/methods/paddle.py``).
- alpha-TIM: Veilleux et al., "Realistic Evaluation of Transductive Few-Shot Learning",
  NeurIPS 2021, official repo ``oveilleux/Realistic_Transductive_Few_Shot`` (Dirichlet config).
- TransCLIP-FS: Zanella et al., "Boosting Vision-Language Models with Transduction",
  NeurIPS 2024, official repo ``MaxZanella/transduction-for-vlms`` (``TransCLIP_solver``,
  few-shot mode).
- LEIP: Zhang, Batista, and Kanhere, arXiv:2604.01651, Algorithm 1.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, digamma
from sklearn.covariance import ledoit_wolf_shrinkage

FLOOR = 1e-6; EPS = 1e-12


def lsm(L): return L - logsumexp(L, axis=1, keepdims=True)
def norm_prior(p):
    p = np.clip(np.nan_to_num(np.asarray(p, float), nan=0.0), FLOOR, None); return p / p.sum()
def onehot(y, C): return np.eye(C)[y]


# ---------------- posterior-space ----------------
def em_prior(logp, C, iters=500, tol=1e-8, map_a=None):
    pi = np.ones(C) / C; N = len(logp)
    for _ in range(iters):
        post = np.exp(lsm(logp + np.log(pi)))
        if map_a is None: new = post.mean(0)
        else: new = (post.sum(0) + map_a) / (N + C * map_a)
        if np.abs(new - pi).sum() < tol: pi = new; break
        pi = new
    return norm_prior(pi)


def bcts(Lva, yva, C):
    def f(th):
        T = np.exp(th[0]); b = th[1:]
        lp = lsm(Lva / T + b); return -lp[np.arange(len(yva)), yva].mean() + 1e-3 * (b ** 2).sum()
    r = minimize(f, np.zeros(1 + C), method="L-BFGS-B")
    return np.exp(r.x[0]), r.x[1:]


def simplex_ls(M, q):
    """min ||M p - q||^2 s.t. p in simplex (SLSQP)."""
    C = M.shape[1]
    f = lambda p: ((M @ p - q) ** 2).sum()
    g = lambda p: 2 * M.T @ (M @ p - q)
    r = minimize(f, np.ones(C) / C, jac=g, method="SLSQP", bounds=[(0, 1)] * C,
                 constraints=({"type": "eq", "fun": lambda p: p.sum() - 1},), options={"maxiter": 500, "ftol": 1e-12})
    return norm_prior(r.x)


def acc_hard(pred_L, yL, pred_P, C):
    M = np.zeros((C, C))
    for j in range(C):
        m = yL == j; M[:, j] = np.bincount(pred_L[m], minlength=C) / m.sum() if m.sum() else 1.0 / C
    return simplex_ls(M, np.bincount(pred_P, minlength=C) / len(pred_P)), M


def pacc(P_L, yL, P_P, C):
    M = np.zeros((C, C))
    for j in range(C):
        m = yL == j; M[:, j] = P_L[m].mean(0) if m.sum() else 1.0 / C
    return simplex_ls(M, P_P.mean(0))


def kdey_ml(P_L, yL, P_P, C, bw=0.1, iters=1000, tol=1e-8):
    logd = np.zeros((len(P_P), C))
    for c in range(C):
        X = P_L[yL == c]
        d2 = (P_P ** 2).sum(1)[:, None] - 2 * P_P @ X.T + (X ** 2).sum(1)[None]
        logd[:, c] = logsumexp(-np.maximum(d2, 0) / (2 * bw ** 2), axis=1) - np.log(len(X))
    pi = np.ones(C) / C
    for _ in range(iters):
        r = np.exp(lsm(logd + np.log(pi))); new = r.mean(0)
        if np.abs(new - pi).sum() < tol: pi = new; break
        pi = new
    return norm_prior(pi)


def _hist(x, b): return np.histogram(x, bins=b, range=(0, 1))[0] / max(len(x), 1)
def _hd(p, q): return np.sqrt(np.clip(1 - np.sqrt(p * q).sum(), 0, None))


def hdy_bin(sp, sn, st):
    prevs = np.linspace(0, 1, 101); res = []
    for b in range(10, 110, 10):
        hp, hn, ht = _hist(sp, b), _hist(sn, b), _hist(st, b)
        d = [_hd(a * hp + (1 - a) * hn, ht) for a in prevs]; res.append(prevs[int(np.argmin(d))])
    return float(np.median(res))


def dys_bin(sp, sn, st, nb=8, tol=1e-5):
    hp, hn, ht = _hist(sp, nb), _hist(sn, nb), _hist(st, nb)
    f = lambda a: _hd(a * hp + (1 - a) * hn, ht)
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        m1 = lo + (hi - lo) / 3; m2 = hi - (hi - lo) / 3
        if f(m1) < f(m2): hi = m2
        else: lo = m1
    return (lo + hi) / 2


def ovr(fn, P_L, yL, P_P, C):
    if C == 2:
        p = fn(P_L[yL == 1, 1], P_L[yL == 0, 1], P_P[:, 1]); return norm_prior([1 - p, p])
    v = np.array([fn(P_L[yL == c, c], P_L[yL != c, c], P_P[:, c]) for c in range(C)])
    if v.sum() <= 0: v = np.ones(C)
    return norm_prior(v / v.sum())


def bayes_acc(predL, yL, predP, C, rng, iters=2000, burn=500):
    Lcnt = np.zeros((C, C))
    for p, y in zip(predL, yL): Lcnt[p, y] += 1
    q = np.bincount(predP, minlength=C)
    pi = np.ones(C) / C; M = (Lcnt + 1) / (Lcnt + 1).sum(0, keepdims=True); acc = np.zeros(C); n = 0
    for it in range(iters):
        Z = np.zeros((C, C))  # [pred j, true y]
        for j in range(C):
            if q[j] == 0: continue
            w = pi * M[j]; w = w / w.sum(); Z[j] = rng.multinomial(q[j], w)
        pi = rng.dirichlet(1 + Z.sum(0))
        for y in range(C): M[:, y] = rng.dirichlet(1 + Lcnt[:, y] + Z[:, y])
        if it >= burn: acc += pi; n += 1
    return norm_prior(acc / n)


def leip(Pcal, recall, C):
    """Zhang, Batista, Kanhere (arXiv:2604.01651), Algorithm 1. Pcal: calibrated pool posteriors; p_s uniform."""
    conf = Pcal.max(1); N = len(Pcal)
    def run(n):
        k = int(np.floor(n / 100.0 * N))
        order = np.argsort(-conf, kind="stable")
        if k <= 0: return None
        A, B = order[:k], order[k:]  # B already in descending confidence
        cnt = np.bincount(Pcal[A].argmax(1), minlength=C).astype(float)
        for i in B:
            pa = cnt / cnt.sum(); w = pa * Pcal[i]
            j = int(np.argmax(w)) if w.sum() > 0 else int(np.argmax(Pcal[i])); cnt[j] += 1
        pe = cnt / cnt.sum()
        lab = np.argmax(pe[None] * Pcal, 1)
        return np.bincount(lab, minlength=C) / N
    r = run(recall.min() * 100)
    if r is None: r = run(recall.mean() * 100)
    if r is None: r = np.ones(C) / C
    return norm_prior(r)


# ---------------- feature-space ----------------
def dfm(FL, yL, FP, C):
    M = np.stack([FL[yL == c].mean(0) for c in range(C)], 1)
    return simplex_ls(M, FP.mean(0))


def rff(X, Om, b): return np.sqrt(2.0 / Om.shape[1]) * np.cos(X @ Om + b)


def bavardage(XL, yL, XP, C, T_km=10, nIter_km=5, T_vb=4, nIter_vb=5, clp=5.0, alpha0=2.0, beta_o=10.0):
    """numpy port of yhu01/BAVARDAGE (bavardage.py + vb_equi_iso.py), preprocess MESV, base := labeled set."""
    nL = len(XL)
    mu_b = XL.mean(0, keepdims=True)
    B = XL - mu_b; D = np.vstack([XL, XP]) - mu_b                      # M
    B = B / np.linalg.norm(B, axis=1, keepdims=True); D = D / np.linalg.norm(D, axis=1, keepdims=True)  # E
    U, _, _ = np.linalg.svd(D.T, full_matrices=False)                   # S
    Dp = D @ U
    covs = []                                                            # V
    for c in range(C):
        Bc = B[yL == c]; res = Bc - Bc.mean(0, keepdims=True); covs.append(res.T @ res)
    covs = np.stack(covs); norms = np.linalg.norm(covs, axis=(1, 2), keepdims=True)
    Sw = (covs / norms).mean(0) * norms.mean(0) + np.eye(B.shape[1]) * 1e-6
    SwU = np.linalg.inv(U.T @ np.linalg.inv(Sw) @ U)
    e, v = np.linalg.eigh(SwU); o = np.argsort(-e); e, v = e[o], v[:, o]
    Xr = Dp @ v
    scal = np.minimum(np.clip(e, 1e-30, None) ** -0.5, clp)
    Y1 = onehot(yL, C)
    # soft k-means init on Dp
    mus = np.stack([Dp[:nL][yL == c].mean(0) for c in range(C)])
    for _ in range(nIter_km):
        d2 = ((Dp ** 2).sum(1)[:, None] - 2 * Dp @ mus.T + (mus ** 2).sum(1)[None])
        r = np.exp(lsm(-d2 * T_km)); r[:nL] = Y1
        mus = (r.T @ Dp) / r.sum(0)[:, None]
    sigma2 = 1.0 / T_vb; wDim = C - 1
    for _ in range(nIter_vb):
        # M step
        alpha_k = r[nL:].sum(0) + alpha0
        Y = Xr * scal[None]
        Ymus = (r.T @ Y) / (r.sum(0)[:, None] + beta_o)
        q, _ = np.linalg.qr((Ymus[1:] - Ymus[:1]).T)
        Xp = Y @ q
        beta_k = beta_o + r.sum(0)
        mu_k = (r.T @ Xp) / beta_k[:, None]
        # E step
        lnPi = digamma(alpha_k) - digamma(alpha_k.sum())
        d2 = ((Xp[:, None, :] - mu_k[None]) ** 2).sum(2)
        lnP = -d2 / (2 * sigma2) - (wDim / 2.) * np.log(2 * np.pi) - wDim / (2 * beta_k[None])
        r = np.exp(lsm(lnPi[None] + lnP)); r[:nL] = Y1
    alpha_k = r[nL:].sum(0) + alpha0
    return norm_prior(alpha_k / alpha_k.sum()), r[nL:]


def paddle(XS, yS, XQ, C, iters=100):
    """numpy port of SegoleneMartin/PADDLE src/methods/paddle.py (alpha = n_query)."""
    XQ = XQ.copy(); XS = XS.copy()
    mn, mx = XQ.min(0, keepdims=True), XQ.max(0, keepdims=True)
    dist = mx - mn; dist[dist == 0] = 1.0; scale = 1.0 / dist
    XQ = XQ * scale - mn; XS = XS * scale - mn
    Y1 = onehot(yS, C); n = len(XQ); alpha = float(n)
    w = (Y1.T @ XS) / Y1.sum(0)[:, None]; v = np.zeros(C)
    for _ in range(iters):
        logits = XQ @ w.T - 0.5 * (w ** 2).sum(1)[None] - 0.5 * (XQ ** 2).sum(1)[:, None]
        u = np.exp(lsm(logits + alpha * v[None] / n))
        v = np.log(u.mean(0) + 1e-6) + 1
        w = (u.T @ XQ + Y1.T @ XS) / (u.sum(0) + Y1.sum(0))[:, None]
    return norm_prior(u.mean(0)), u


def alpha_tim(XS, yS, XQ, C, temp=15.0, alpha=7.0, lr=1e-4, iters=1000):
    """torch-CPU port of oveilleux/Realistic_Transductive_Few_Shot ALPHA-TIM (dirichlet config)."""
    import torch
    S = torch.tensor(XS, dtype=torch.float32); Q = torch.tensor(XQ, dtype=torch.float32)
    S = torch.nn.functional.normalize(S, dim=1); Q = torch.nn.functional.normalize(Q, dim=1)
    ys = torch.tensor(yS); Y1 = torch.nn.functional.one_hot(ys, C).float()
    W = (Y1.T @ S) / Y1.sum(0)[:, None]; W.requires_grad_()
    opt = torch.optim.Adam([W], lr=lr)
    def logits(X): return temp * (X @ W.T - 0.5 * (W ** 2).sum(1)[None] - 0.5 * (X ** 2).sum(1)[:, None])
    for _ in range(iters):
        ls, lq = logits(S), logits(Q); qp = lq.softmax(1)
        ce = -(Y1 * torch.log(ls.softmax(1) + 1e-12)).sum(1).mean()
        q_ent = (1 - (qp.mean(0) ** alpha).sum()) / (alpha - 1)
        q_cond = ((1 - ((qp + 1e-12) ** alpha).sum(1)) / (alpha - 1)).mean()
        loss = ce - (q_ent - q_cond)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): qp = logits(Q).softmax(1).numpy().astype(float)
    return norm_prior(qp.mean(0)), qp


def transclip_fs(XS, yS, XV, yV, XQ, C, yhat_logits):
    """torch-CPU port of MaxZanella/transduction-for-vlms TransCLIP_solver (few-shot).
    yhat_logits: (N, C) initial logits for the query (100*x@text or 100*x@protos)."""
    import torch
    F = torch.nn.functional
    q = torch.tensor(XQ, dtype=torch.float32); s = torch.tensor(XS, dtype=torch.float32)
    v = torch.tensor(XV, dtype=torch.float32); ys = torch.tensor(yS); yv = torch.tensor(yV)
    N, d = q.shape; nS = s.shape[0]; K = C
    y_hat = F.softmax(torch.tensor(yhat_logits, dtype=torch.float32), 1); z = y_hat.clone()
    lam = 0.5; gammas = [0.002, 0.01, 0.02, 0.2]; max_iter = 10; nn_ = 3
    Ys = F.one_hot(ys, K).float()
    mu = Ys.T @ s; mu = mu / mu.norm(dim=-1, keepdim=True)
    std = torch.ones(d) / d
    neighbor = torch.argmax(v @ q.T, dim=1)
    # affinity: rows = [support; query], cols = query (kNN=3, excluding top-1 as in official)
    aff = torch.cat([s @ q.T, q @ q.T], 0)
    knn = aff.topk(nn_ + 1, -1).indices[:, 1:]
    rows = torch.arange(nS + N).unsqueeze(1).repeat(1, nn_).flatten(); cols = knn.flatten()
    W = torch.sparse_coo_tensor(torch.stack([rows, cols]), aff[rows, cols], size=(nS + N, N)).coalesce()
    WT = W.t().coalesce(); Wq = torch.sparse_coo_tensor(torch.stack([rows[rows >= nS] - nS, cols[rows >= nS]]),
                                                       aff[rows[rows >= nS], cols[rows >= nS]], size=(N, N)).coalesce()
    def lik(mu, std): return -0.5 * (((q[:, None, :] - mu[None]) ** 2) / std[None, None]).sum(2)
    best_val, best_z = -1, None
    for g in gammas:
        for k in range(max_iter + 1):
            L = lik(mu, std)
            for _ in range(5):  # z update (row order fixed: z_full = [support one-hot; query z])
                zf = torch.cat([Ys, z], 0)
                inter = L + (50 / (nn_ * 2)) * (torch.sparse.mm(WT, zf) + torch.sparse.mm(Wq, z))
                inter = inter - inter.max(1, keepdim=True)[0]
                inter = (y_hat ** lam) * torch.exp(inter / 50)
                z = inter / inter.sum(1, keepdim=True)
            if k == max_iter:
                acc_val = (z[neighbor].argmax(1) == yv).float().mean().item()
                if acc_val > best_val: best_val, best_z = acc_val, z.clone()
                break
            wq = z / N; ws = (g * 50 / nS) * Ys
            mu = (wq.T @ q + ws.T @ s) / (z.sum(0) / N + g * 50 / nS * Ys.sum(0))[:, None]
            mu = mu / mu.norm(dim=-1, keepdim=True)
            st = (1 / N) * torch.einsum('ij,ijk->k', z, (q[:, None, :] - mu[None]) ** 2)
            if g > 0: st = st + (g * 50 / nS) * torch.einsum('ij,ijk->k', Ys, (s[:, None, :] - mu[None]) ** 2)
            std = st / (z.sum() / N + g * 50 / nS * Ys.sum())
    zz = best_z.numpy().astype(float)
    return zz


# ---------------- CovEM / LDA-EM ----------------
def _lw_cov(S, E, blocks=None):
    p = S.shape[0]
    if blocks is None:
        dl = ledoit_wolf_shrinkage(E, assume_centered=True); mu = np.trace(S) / p
        return (1 - dl) * S + dl * mu * np.eye(p)
    out = np.zeros_like(S)
    for b in blocks:
        Sb = S[np.ix_(b, b)]; dl = ledoit_wolf_shrinkage(E[:, b], assume_centered=True); mu = np.trace(Sb) / len(b)
        out[np.ix_(b, b)] = (1 - dl) * Sb + dl * mu * np.eye(len(b))
    return out


def _loggauss(Z, mu, Sig):
    Lc = np.linalg.cholesky(Sig); Li = np.linalg.inv(Lc)
    W = Z @ Li.T; M = mu @ Li.T
    return -0.5 * ((W ** 2).sum(1)[:, None] - 2 * W @ M.T + (M ** 2).sum(1)[None])


def gmm_em(ZL, yL, ZP, C, mode="full", blocks=None, iters=200, tol=1e-6):
    """mode: full | block | fixed (A3 / LDA-EM: mu, Sigma from labeled set only)."""
    RL = onehot(yL, C); nL, N = len(ZL), len(ZP)
    mu = (RL.T @ ZL) / RL.sum(0)[:, None]
    EL = ZL - mu[yL]; S = EL.T @ EL / nL
    Sig = _lw_cov(S, EL, blocks if mode == "block" else None)
    pi = np.ones(C) / C
    ZLZL = ZL.T @ ZL; ZPZP = ZP.T @ ZP
    for it in range(iters):
        r = np.exp(lsm(np.log(pi)[None] + _loggauss(ZP, mu, Sig)))
        new = norm_prior(r.mean(0))
        if mode != "fixed":
            sc = r.T @ ZP; nc = r.sum(0); sl = RL.T @ ZL; nl = RL.sum(0)
            mu = (sl + sc) / (nl + nc)[:, None]
            S = ZLZL + ZPZP
            for c in range(C):
                s_c = sl[c] + sc[c]; n_c = nl[c] + nc[c]
                S += -np.outer(mu[c], s_c) - np.outer(s_c, mu[c]) + n_c * np.outer(mu[c], mu[c])
            S /= (nL + N); S = (S + S.T) / 2
            E = np.vstack([ZL - mu[yL], ZP - mu[r.argmax(1)]])
            Sig = _lw_cov(S, E, blocks if mode == "block" else None)
        done = np.abs(new - pi).sum() < tol; pi = new
        if done: break
    r = np.exp(lsm(np.log(pi)[None] + _loggauss(ZP, mu, Sig)))
    return pi, r, Sig


def pca_proj(XL, XP, d):
    X = np.vstack([XL, XP]); m = X.mean(0)
    assert np.isfinite(X).all()
    try:
        _, _, Vt = np.linalg.svd(X - m, full_matrices=False)
    except np.linalg.LinAlgError:  # gesdd non-convergence fallback -> same SVD via gesvd
        import scipy.linalg
        _, _, Vt = scipy.linalg.svd(X - m, full_matrices=False, lapack_driver="gesvd")
    return (XL - m) @ Vt[:d].T, (XP - m) @ Vt[:d].T, Vt, m


def canon_corr(Sig, blocks):
    out = []
    def isqrt(A):
        e, v = np.linalg.eigh(A); return v @ np.diag(np.clip(e, 1e-12, None) ** -0.5) @ v.T
    for a, b in ((0, 1), (0, 2), (1, 2)):
        A, B = blocks[a], blocks[b]
        M = isqrt(Sig[np.ix_(A, A)]) @ Sig[np.ix_(A, B)] @ isqrt(Sig[np.ix_(B, B)])
        s = np.linalg.svd(M, compute_uv=False); out.append((s[0], s[:3].mean()))
    return np.mean([o[0] for o in out]), np.mean([o[1] for o in out])
