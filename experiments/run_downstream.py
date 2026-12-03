#!/usr/bin/env python
"""Downstream regret experiment R11 (frozen protocol), held-out seeds 35-64.

Usage:
    python -m experiments.run_downstream <task> <K> <seed>
"""
import os, sys, time

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments import config
    from experiments.run_revision import (
        kshot, fit_val, fit_C, metrics, em_count, FEATS, BBS, CGRID, EPS, NPOOL, NDRAW
    )
    from experiments import methods as M
    from experiments.methods import lsm, norm_prior, em_prior
else:
    from . import config
    from .run_revision import (
        kshot, fit_val, fit_C, metrics, em_count, FEATS, BBS, CGRID, EPS, NPOOL, NDRAW
    )
    from . import methods as M
    from .methods import lsm, norm_prior, em_prior


def run(task, K, seed):
    assert 35 <= seed <= 64, "seeds 35-64"
    assert K in (5, 10), "K must be 5 or 10"
    t0 = time.time()

    # ---- copy from r_run.py: read features, main ensemble, T4/b4, swap, P5 folds/P5_te
    Z = {b: dict(np.load(FEATS / f"{task}mnist_{b}.npz")) for b in BBS}
    ytr_all, yva_all, yte = Z["dinov2"]["y_train"], Z["dinov2"]["y_val"], Z["dinov2"]["y_test"]
    C = len(np.unique(ytr_all))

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

    # ---- read revision per-pool priors npz
    npz_path = config.REVISION_PIS_DIR / f"r_{task}_K{K}_s{seed}.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        scenario_arr = data["scenario"]
        draw_arr = data["draw"]
        pi_true_all = data["pi_true"]
        P5_all = data["P5"]
        A3_all = data["A3"]
        P5map_a1_all = data["P5map_a1"]
        P5map_a5_all = data["P5map_a5"]
        P5map_a20_all = data["P5map_a20"]
        P5map_a50_all = data["P5map_a50"]

    # build index (scenario, draw) -> row
    npz_index = {}
    for i in range(len(scenario_arr)):
        key = (str(scenario_arr[i]), int(draw_arr[i]))
        assert key not in npz_index, f"duplicate key {key} in npz"
        npz_index[key] = i

    # ---- output rows
    out_rows = []

    def process_pool(idx, scen, draw):
        y = yte[idx]
        n = len(idx)
        pi_true = norm_prior(np.bincount(y, minlength=C) / n)
        L = Ens_te[idx]

        npz_i = npz_index[(scen, draw)]
        pi_true_npz = pi_true_all[npz_i]
        P5_npz = P5_all[npz_i]
        A3_npz = A3_all[npz_i]
        P5map_a1_npz = P5map_a1_all[npz_i]
        P5map_a5_npz = P5map_a5_all[npz_i]
        P5map_a20_npz = P5map_a20_all[npz_i]
        P5map_a50_npz = P5map_a50_all[npz_i]

        # consistency checks
        assert np.max(np.abs(pi_true - pi_true_npz)) < 1e-12, f"pi_true mismatch for {scen} draw={draw}"
        P5_recalc = em_prior(P5_te[idx], C)
        assert np.max(np.abs(P5_recalc - P5_npz)) < 1e-12, f"P5 mismatch for {scen} draw={draw}"

        # methods pi_hat
        methods_pi = {
            "Oracle": pi_true,
            "P0": None,
            "A3": A3_npz,
            "P5": P5_npz,
            "P5map_a1": P5map_a1_npz,
            "P5map_a5": P5map_a5_npz,
            "P5map_a20": P5map_a20_npz,
            "P5map_a50": P5map_a50_npz,
            "Shrink_0.90": 0.90 * P5_npz + 0.10 / C,
            "Shrink_0.95": 0.95 * P5_npz + 0.05 / C,
        }

        for method, pi_hat in methods_pi.items():
            res = metrics(L, y, pi_hat, pi_true, C)
            out_rows.append({
                "task": task,
                "K": K,
                "seed": seed,
                "scenario": scen,
                "draw": draw,
                "method": method,
                "n": n,
                "nll": res["nll"],
                "acc": res["acc"],
                "bacc": res["bacc"],
            })

    # pool construction, identical to r_run
    process_pool(np.arange(len(yte)), "S0", 0)
    for a, tag in ((1.0, "S1a1"), (0.3, "S1a0.3")):
        for d in range(NDRAW):
            gg = np.random.default_rng(10000 * seed + 100 * d + (0 if a == 1.0 else 1))
            pi = gg.dirichlet(a * np.ones(C))
            cnt = gg.multinomial(NPOOL, pi)
            idx = np.concatenate(
                [gg.choice(np.where(yte == c)[0], k, replace=True) for c, k in enumerate(cnt) if k > 0]
            )
            process_pool(idx, tag, d)

    # save CSV
    out_dir = config.DOWNSTREAM_ROWS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(out_dir / f"d_{task}_K{K}_s{seed}.csv", index=False)

    sec = time.time() - t0
    print(task, K, seed, f"{sec:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python -m experiments.run_downstream <task> <K> <seed>")
        sys.exit(1)
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
