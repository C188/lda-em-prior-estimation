#!/usr/bin/env python
"""Revision experiments R1-R10 analysis (frozen protocol).

Usage:
    python -m experiments.analyze_revision
"""

import os
import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments import config
    from experiments.methods import norm_prior  # noqa: F401
else:
    from . import config
    from .methods import norm_prior  # noqa: F401

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
TASKS = ["pneumonia", "breast", "retina", "derma", "blood", "organc"]
KS = [5, 10]
SEEDS_DEV = list(range(15, 35))
SEEDS_HOLD = list(range(35, 65))
SCENARIOS = ["S0", "S1a1", "S1a0.3"]
S1_SCENARIOS = ["S1a1", "S1a0.3"]
A_LIST = [1, 5, 20, 50]
LAM = [float(x) for x in np.round(np.arange(0, 1.0001, 0.05), 2)]
TAU = [float(x) for x in np.round(np.arange(0, 1.0001, 0.05), 2)]

NPZ_DIR = config.REVISION_PIS_DIR
ROWS_DIR = config.CONFIRM_ROWS_DIR
OUT = config.REVISION_SUMMARY_DIR
OUT.mkdir(parents=True, exist_ok=True)

GRIDS_PRIMARY = [(t, k, s) for t in TASKS for k in KS for s in ["S0", "S1a1"]]
GRIDS_STRONG = [(t, k, "S1a0.3") for t in TASKS for k in KS]
GRIDS_ALL = GRIDS_PRIMARY + GRIDS_STRONG
GRIDS = {
    "PRIMARY": GRIDS_PRIMARY,
    "STRONG": GRIDS_STRONG,
    "ALL": GRIDS_ALL,
}

ASSERTIONS = []

# ---------------------------------------------------------------------------
# helper functions
# ---------------------------------------------------------------------------
def boot(X, rng_seed=0, B=2000):
    """Paired seed bootstrap for shape [n_grids, n_seeds]."""
    X = np.asarray(X, dtype=float)
    if X.shape[1] == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(rng_seed)
    n = X.shape[1]
    stats = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        stats.append(np.nanmean(X[:, idx]))
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def max_bin_from_m(m, C):
    edges = np.linspace(1.0 / C, 1.0, 6)
    b = int(np.digitize(m, edges) - 1)
    b = min(max(b, 0), 4) + 1
    return b


def bin_from_p(p, lower=0.0, upper=1.0):
    edges = np.linspace(lower, upper, 6)
    b = int(np.digitize(p, edges) - 1)
    b = min(max(b, 0), 4) + 1
    return b


def pihat_for_row(row, kind, param=None):
    C = row["C"]
    if kind == "Uniform":
        return np.full(C, 1.0 / C, dtype=float)
    if kind == "Shrink":
        lam = float(param)
        return lam * np.asarray(row["P5"]) + (1.0 - lam) / C
    if kind == "P5map":
        a = int(param)
        return np.asarray(row[f"P5map_a{a}"])
    if kind == "Sel_P5":
        tau = float(param)
        denom = 1.0 - 1.0 / C
        s = (float(np.max(row["P5"])) - 1.0 / C) / denom if denom > 0 else 0.0
        return np.asarray(row["A3"]) if s < tau else np.asarray(row["P5"])
    if kind == "Sel_A3":
        tau = float(param)
        denom = 1.0 - 1.0 / C
        s = (float(np.max(row["A3"])) - 1.0 / C) / denom if denom > 0 else 0.0
        return np.asarray(row["A3"]) if s < tau else np.asarray(row["P5"])
    if kind == "P0":
        return np.zeros(C, dtype=float)
    return np.asarray(row[kind])


def pool_metric_value(row, kind, param, metric):
    ph = pihat_for_row(row, kind, param)
    pt = np.asarray(row["pi_true"])
    C = row["C"]
    n = row["n"]
    if metric == "l1":
        return float(np.sum(np.abs(ph - pt)))
    if metric == "ae":
        return float(np.sum(np.abs(ph - pt)) / C)
    if metric == "rae":
        eps = 1.0 / (2.0 * n)
        ps = (pt + eps) / (1.0 + C * eps)
        qs = (ph + eps) / (1.0 + C * eps)
        return float(np.mean(np.abs(qs - ps) / ps))
    if metric == "l1_to_uniform":
        return float(np.sum(np.abs(ph - 1.0 / C)))
    raise ValueError(f"unknown metric {metric}")


_NPZ_CACHE = {}


def npz_metric_matrix(data, grids, kind, param, metric):
    grids_t = tuple(grids)
    key = (id(data), grids_t, kind, float(param) if param is not None else None, metric)
    if key in _NPZ_CACHE:
        return _NPZ_CACHE[key].copy()

    seeds = sorted(data["seed"].unique())
    seed_idx = {s: i for i, s in enumerate(seeds)}
    grid_idx = {g: i for i, g in enumerate(grids_t)}
    X = np.full((len(grids_t), len(seeds)), np.nan)

    rows = []
    for _, r in data.iterrows():
        g = (r["task"], r["K"], r["scenario"])
        if g not in grid_idx:
            continue
        v = pool_metric_value(r, kind, param, metric)
        rows.append((g, r["seed"], v))

    if rows:
        pv = pd.DataFrame(rows, columns=["grid", "seed", "value"])
        gmean = pv.groupby(["grid", "seed"])["value"].mean().reset_index()
        for _, z in gmean.iterrows():
            gi = grid_idx[z["grid"]]
            si = seed_idx[z["seed"]]
            X[gi, si] = z["value"]

    _NPZ_CACHE[key] = X.copy()
    return X


def npz_metric_scope(data, scope, kind, param, metric):
    return npz_metric_matrix(data, GRIDS[scope], kind, param, metric)


def aggregate_pool_values(pool_vals, grids):
    """pool_vals columns must include task,K,seed,scenario,draw,value."""
    grids_t = tuple(grids)
    seeds = sorted(pool_vals["seed"].unique())
    grid_idx = {g: i for i, g in enumerate(grids_t)}
    seed_idx = {s: i for i, s in enumerate(seeds)}
    X = np.full((len(grids_t), len(seeds)), np.nan)

    if len(pool_vals) == 0:
        return X

    g = pool_vals.groupby(["task", "K", "scenario", "seed"])["value"].mean().reset_index()
    for _, r in g.iterrows():
        key = (r["task"], r["K"], r["scenario"])
        if key in grid_idx:
            X[grid_idx[key], seed_idx[r["seed"]]] = r["value"]
    return X


# ---------------------------------------------------------------------------
# input assertions and reading
# ---------------------------------------------------------------------------
t_start = time.time()

for task in TASKS:
    for K in KS:
        for seed in range(15, 65):
            f = NPZ_DIR / f"r_{task}_K{K}_s{seed}.npz"
            assert f.exists(), f"missing npz: {f}"
print(f"npz existence check passed ({time.time()-t_start:.2f}s)")

t_rows = time.time()
for task in TASKS:
    for K in KS:
        for seed in SEEDS_HOLD:
            f = ROWS_DIR / f"rows_{task}_K{K}_s{seed}.csv"
            assert f.exists(), f"missing rows: {f}"
ASSERTIONS.append("all 600 npz files exist")
ASSERTIONS.append("all 360 rows files exist")
print(f"rows existence check passed ({time.time()-t_rows:.2f}s)")

# read all npz into one long table
t_read = time.time()
npz_records = []
for task in TASKS:
    for K in KS:
        for seed in range(15, 65):
            f = NPZ_DIR / f"r_{task}_K{K}_s{seed}.npz"
            with np.load(f, allow_pickle=False) as data:
                scenario = data["scenario"]
                draw = data["draw"]
                n = data["n"]
                uniq = data["uniq"]
                pi_true = data["pi_true"]
                method_names = ["P3", "P4", "P5", "CC", "A3", "LRpca", "T1"]
                method_data = {m: data[m] for m in method_names}
                map_data = {a: data[f"P5map_a{a}"] for a in A_LIST}
                hit_data = {m: data[f"hit_{m}"] for m in ["P3", "P4", "P5", "LRpca"]}
                it_data = {m: data[f"it_{m}"] for m in ["P3", "P4", "P5", "LRpca"]}
                for i in range(len(scenario)):
                    C = int(pi_true.shape[1])
                    rec = {
                        "task": task,
                        "K": K,
                        "seed": int(seed),
                        "scenario": str(scenario[i]),
                        "draw": int(draw[i]),
                        "n": int(n[i]),
                        "uniq": float(uniq[i]),
                        "C": C,
                        "pi_true": np.asarray(pi_true[i], dtype=float),
                    }
                    for m in method_names:
                        rec[m] = np.asarray(method_data[m][i], dtype=float)
                    for a in A_LIST:
                        rec[f"P5map_a{a}"] = np.asarray(map_data[a][i], dtype=float)
                    for m in ["P3", "P4", "P5", "LRpca"]:
                        rec[f"hit_{m}"] = bool(hit_data[m][i])
                        rec[f"it_{m}"] = int(it_data[m][i])
                    rec["LRpca_C"] = float(data["LRpca_C"][i]) if "LRpca_C" in data.files else np.nan
                    npz_records.append(rec)

df = pd.DataFrame(npz_records)
df_hold = df[df["seed"].isin(SEEDS_HOLD)].copy()
df_dev = df[df["seed"].isin(SEEDS_DEV)].copy()
print(f"npz read into long table: {len(df)} pools ({time.time()-t_read:.2f}s)")

# read rows files
t_read_rows = time.time()
rows_dfs = []
for task in TASKS:
    for K in KS:
        for seed in SEEDS_HOLD:
            f = ROWS_DIR / f"rows_{task}_K{K}_s{seed}.csv"
            rows_dfs.append(pd.read_csv(f))
rows_all = pd.concat(rows_dfs, ignore_index=True)
rows_hold = rows_all[rows_all["seed"].isin(SEEDS_HOLD)].copy()
pool_keys = ["task", "K", "seed", "scenario", "draw"]
print(f"rows read: {len(rows_hold)} rows ({time.time()-t_read_rows:.2f}s)")

# ---------------------------------------------------------------------------
# DEV selection
# ---------------------------------------------------------------------------
t_sel = time.time()
dev_selection_rows = []

# lambda curves
lam_means_primary = {}
lam_means_all = {}
for lam in LAM:
    X1 = npz_metric_scope(df_dev, "PRIMARY", "Shrink", lam, "l1")
    X2 = npz_metric_scope(df_dev, "ALL", "Shrink", lam, "l1")
    m1 = float(np.nanmean(X1))
    m2 = float(np.nanmean(X2))
    lam_means_primary[lam] = m1
    lam_means_all[lam] = m2
    dev_selection_rows.append(dict(param="lambda", value=lam, scope="PRIMARY", mean_l1=m1))
    dev_selection_rows.append(dict(param="lambda", value=lam, scope="ALL", mean_l1=m2))

lambda_star = min(lam_means_primary, key=lambda x: (lam_means_primary[x], -x))
lambda_star_all = min(lam_means_all, key=lambda x: (lam_means_all[x], -x))

# a curve (P5map)
a_means = {}
for a in A_LIST:
    X = npz_metric_scope(df_dev, "PRIMARY", "P5map", a, "l1")
    m = float(np.nanmean(X))
    a_means[a] = m
    dev_selection_rows.append(dict(param="a", value=a, scope="PRIMARY", mean_l1=m))
a_star = min(a_means, key=lambda x: (a_means[x], x))

# tau curves, both selectors on DEV ALL
tau_p5_means = {}
tau_a3_means = {}
for tau in TAU:
    X1 = npz_metric_scope(df_dev, "ALL", "Sel_P5", tau, "l1")
    X2 = npz_metric_scope(df_dev, "ALL", "Sel_A3", tau, "l1")
    m1 = float(np.nanmean(X1))
    m2 = float(np.nanmean(X2))
    tau_p5_means[tau] = m1
    tau_a3_means[tau] = m2
    dev_selection_rows.append(dict(param="Sel_P5", value=tau, scope="ALL", mean_l1=m1))
    dev_selection_rows.append(dict(param="Sel_A3", value=tau, scope="ALL", mean_l1=m2))

tau_star_p5 = min(tau_p5_means, key=lambda x: (tau_p5_means[x], x))
tau_star_a3 = min(tau_a3_means, key=lambda x: (tau_a3_means[x], x))

dev_selection_df = pd.DataFrame(dev_selection_rows)
print(
    f"DEV selection done ({time.time()-t_sel:.2f}s): "
    f"lambda*={lambda_star:.2f}, lambda*_all={lambda_star_all:.2f}, "
    f"a*={a_star}, tau*_P5={tau_star_p5:.2f}, tau*_A3={tau_star_a3:.2f}"
)

# ---------------------------------------------------------------------------
# R1 main table
# ---------------------------------------------------------------------------
t_r1 = time.time()
R1_METHODS = [
    ("A3", "A3", None),
    ("P5", "P5", None),
    ("P3", "P3", None),
    ("P4", "P4", None),
    ("T1", "T1", None),
    ("CC", "CC", None),
    ("Uniform", "Uniform", None),
    ("Shrink(λ*)", "Shrink", lambda_star),
    ("Shrink(λ*_all)", "Shrink", lambda_star_all),
    ("P5map(a*)", "P5map", a_star),
    ("LRpca", "LRpca", None),
    ("Sel_P5(τ*)", "Sel_P5", tau_star_p5),
    ("Sel_A3(τ*)", "Sel_A3", tau_star_a3),
]

r1_rows = []
for scope in ["PRIMARY", "STRONG", "ALL"]:
    grids_scope = GRIDS[scope]
    a3_cache = {}
    for metric in ["l1", "ae", "rae"]:
        Xa3 = npz_metric_scope(df_hold, scope, "A3", None, metric)
        a3_cache[metric] = Xa3
    for label, kind, param in R1_METHODS:
        for metric in ["l1", "ae", "rae"]:
            Xm = npz_metric_scope(df_hold, scope, kind, param, metric)
            mean_m = float(np.nanmean(Xm))
            if label == "A3":
                delta = 0.0
                lo = 0.0
                hi = 0.0
                wins = 0
            else:
                Xa3 = a3_cache[metric]
                D = Xm - Xa3
                delta = float(np.nanmean(D))
                lo, hi = boot(D)
                wins = int(np.nansum(np.nanmean(Xm, axis=1) < np.nanmean(Xa3, axis=1)))
            r1_rows.append(
                dict(
                    method=label,
                    scope=scope,
                    metric=metric,
                    mean=mean_m,
                    delta=delta,
                    lo=lo,
                    hi=hi,
                    wins=wins,
                )
            )

r_table_df = pd.DataFrame(r1_rows)
print(f"R1 done ({time.time()-t_r1:.2f}s)")

# ---------------------------------------------------------------------------
# R2 stratified table
# ---------------------------------------------------------------------------
t_r2 = time.time()
r2_rows = []
for K in KS:
    for scenario in SCENARIOS:
        layer_grids = [(t, K, scenario) for t in TASKS]
        for method in ["A3", "P5", "T1", "Uniform"]:
            X = npz_metric_matrix(df_hold, layer_grids, method, None, "l1")
            mean = float(np.nanmean(X))
            r2_rows.append(
                dict(
                    K=K,
                    scenario=scenario,
                    method=method,
                    mean_l1=mean,
                    diff_method="",
                    diff_point=np.nan,
                    diff_lo=np.nan,
                    diff_hi=np.nan,
                    a3_wins=np.nan,
                )
            )
        Xa3 = npz_metric_matrix(df_hold, layer_grids, "A3", None, "l1")
        for comp in ["P5", "T1"]:
            Xo = npz_metric_matrix(df_hold, layer_grids, comp, None, "l1")
            D = Xa3 - Xo
            point = float(np.nanmean(D))
            lo, hi = boot(D)
            wins = int(np.nansum(np.nanmean(Xa3, axis=1) < np.nanmean(Xo, axis=1)))
            r2_rows.append(
                dict(
                    K=K,
                    scenario=scenario,
                    method=f"A3-{comp}",
                    mean_l1=np.nan,
                    diff_method=comp,
                    diff_point=point,
                    diff_lo=lo,
                    diff_hi=hi,
                    a3_wins=wins,
                )
            )

r_strata_df = pd.DataFrame(r2_rows)
print(f"R2 done ({time.time()-t_r2:.2f}s)")

# ---------------------------------------------------------------------------
# R3 / R4 sweep descriptive on HOLD
# ---------------------------------------------------------------------------
t_sweep = time.time()
shrink_sweep_rows = []
for lam in LAM:
    for scope in ["PRIMARY", "STRONG"]:
        Xl = npz_metric_scope(df_hold, scope, "Shrink", lam, "l1")
        Xr = npz_metric_scope(df_hold, scope, "Shrink", lam, "rae")
        shrink_sweep_rows.append(
            dict(
                param="Shrink",
                value=lam,
                scope=scope,
                mean_l1=float(np.nanmean(Xl)),
                mean_rae=float(np.nanmean(Xr)),
            )
        )
for a in A_LIST:
    for scope in ["PRIMARY", "STRONG"]:
        Xl = npz_metric_scope(df_hold, scope, "P5map", a, "l1")
        Xr = npz_metric_scope(df_hold, scope, "P5map", a, "rae")
        shrink_sweep_rows.append(
            dict(
                param="P5map_a",
                value=a,
                scope=scope,
                mean_l1=float(np.nanmean(Xl)),
                mean_rae=float(np.nanmean(Xr)),
            )
        )

r_shrink_sweep_df = pd.DataFrame(shrink_sweep_rows)
print(f"R3/R4 sweep done ({time.time()-t_sweep:.2f}s)")

# ---------------------------------------------------------------------------
# R5 shrinkage diagnostics
# ---------------------------------------------------------------------------
t_r5 = time.time()
SLOPE_METHODS = ["A3", "P5", "T1", "P3", "LRpca"]
POOLS_TYPES = ["both", "S1a1", "S1a0.3"]


def slope_for_pools(grp, method):
    x_parts = []
    y_parts = []
    for _, r in grp.iterrows():
        C = r["C"]
        x = np.asarray(r["pi_true"]) - 1.0 / C
        y = np.asarray(r[method]) - 1.0 / C
        if np.all(np.isnan(y)):
            continue
        x_parts.append(x)
        y_parts.append(y)
    if not x_parts:
        return np.nan
    x = np.concatenate(x_parts)
    y = np.concatenate(y_parts)
    ssxx = float(np.sum(x * x))
    if ssxx <= 1e-12:
        return np.nan
    return float(np.sum(x * y) / ssxx)


slope_records = []
for (task, K, seed), grp in df_hold.groupby(["task", "K", "seed"]):
    for method in SLOPE_METHODS:
        for pools in POOLS_TYPES:
            if pools == "both":
                sub = grp[grp["scenario"].isin(S1_SCENARIOS)]
            else:
                sub = grp[grp["scenario"] == pools]
            if len(sub) == 0:
                continue
            s = slope_for_pools(sub, method)
            slope_records.append(
                dict(task=task, K=K, seed=seed, method=method, pools=pools, slope=s)
            )

slope_df = pd.DataFrame(slope_records)

slope_out_rows = []
# per (task,K,method,pools)
for (task, K, method, pools), sub in slope_df.groupby(["task", "K", "method", "pools"]):
    vals = sub.set_index("seed")["slope"].reindex(SEEDS_HOLD).values.reshape(1, -1)
    mean = float(np.nanmean(vals))
    lo, hi = boot(vals)
    slope_out_rows.append(
        dict(
            part="grid",
            task=task,
            K=K,
            method=method,
            pools=pools,
            mean=mean,
            lo=lo,
            hi=hi,
            n=len(SEEDS_HOLD),
        )
    )

# global average over 12 (task,K)
for method in SLOPE_METHODS:
    for pools in POOLS_TYPES:
        X = np.full((len(TASKS) * len(KS), len(SEEDS_HOLD)), np.nan)
        row_idx = 0
        for task in TASKS:
            for K in KS:
                sub = slope_df[
                    (slope_df["task"] == task)
                    & (slope_df["K"] == K)
                    & (slope_df["method"] == method)
                    & (slope_df["pools"] == pools)
                ]
                vals = sub.set_index("seed")["slope"].reindex(SEEDS_HOLD).values
                X[row_idx, :] = vals
                row_idx += 1
        mean = float(np.nanmean(X))
        lo, hi = boot(X)
        slope_out_rows.append(
            dict(
                part="global",
                task="ALL",
                K="ALL",
                method=method,
                pools=pools,
                mean=mean,
                lo=lo,
                hi=hi,
                n=len(TASKS) * len(KS),
            )
        )

r_slope_df = pd.DataFrame(slope_out_rows)

# signed bias: max true class
bias_records = []
for scenario in S1_SCENARIOS:
    sub_scen = df_hold[df_hold["scenario"] == scenario]
    for method in SLOPE_METHODS:
        for _, r in sub_scen.iterrows():
            C = r["C"]
            pt = np.asarray(r["pi_true"])
            c_star = int(np.argmax(pt))
            m = float(pt[c_star])
            ph = np.asarray(r[method])
            bias = float(ph[c_star] - m)
            b = max_bin_from_m(m, C)
            bias_records.append(
                dict(task=r["task"], K=r["K"], scenario=scenario, method=method, bin=b, bias=bias)
            )

bias_df_max = pd.DataFrame(bias_records)
bias_max_group = (
    bias_df_max.groupby(["task", "K", "scenario", "method", "bin"])["bias"].mean().reset_index()
)
bias_max_out = (
    bias_max_group.groupby(["scenario", "method", "bin"])["bias"]
    .agg(mean_bias="mean", n_groups="count")
    .reset_index()
)
bias_max_out = bias_max_out.assign(type="max", task="ALL")

# binary signed bias
binary_bias_records = []
for task in ["pneumonia", "breast"]:
    sub = df_hold[(df_hold["task"] == task) & (df_hold["scenario"].isin(S1_SCENARIOS))]
    for method in SLOPE_METHODS:
        for _, r in sub.iterrows():
            pt = np.asarray(r["pi_true"])
            p1 = float(pt[1])
            ph = np.asarray(r[method])
            b = bin_from_p(p1, 0.0, 1.0)
            binary_bias_records.append(
                dict(task=task, method=method, bin=b, bias=float(ph[1] - p1))
            )

binary_bias_df = pd.DataFrame(binary_bias_records)
binary_bias_out = (
    binary_bias_df.groupby(["task", "method", "bin"])["bias"]
    .agg(mean_bias="mean", n_pools="count")
    .reset_index()
)
binary_bias_out = binary_bias_out.assign(type="binary", scenario="S1a1+S1a0.3", n_groups=np.nan)

r_bias_df = pd.concat(
    [
        bias_max_out[["type", "task", "scenario", "bin", "method", "mean_bias", "n_groups"]],
        binary_bias_out[["type", "task", "scenario", "bin", "method", "mean_bias", "n_groups"]],
    ],
    ignore_index=True,
)
r_bias_df["n_pools"] = np.nan
for i, row in r_bias_df.iterrows():
    if row["type"] == "binary":
        bdf = binary_bias_out[
            (binary_bias_out["task"] == row["task"])
            & (binary_bias_out["method"] == row["method"])
            & (binary_bias_out["bin"] == row["bin"])
        ]
        if len(bdf):
            r_bias_df.at[i, "n_pools"] = bdf["n_pools"].iloc[0]
        r_bias_df.at[i, "n_groups"] = np.nan
print(f"R5 done ({time.time()-t_r5:.2f}s)")

# ---------------------------------------------------------------------------
# R6 selector proportions
# ---------------------------------------------------------------------------
t_r6 = time.time()
r6_rows = []
for sel_name, tau, kind in [("Sel_P5", tau_star_p5, "Sel_P5"), ("Sel_A3", tau_star_a3, "Sel_A3")]:
    for scope in ["PRIMARY", "STRONG", "ALL"]:
        grid_set = {g for g in GRIDS[scope]}
        sub = df_hold[df_hold.apply(lambda r: (r["task"], r["K"], r["scenario"]) in grid_set, axis=1)]
        uses = 0
        total = 0
        for _, r in sub.iterrows():
            C = r["C"]
            denom = 1.0 - 1.0 / C
            if kind == "Sel_P5":
                s = (float(np.max(r["P5"])) - 1.0 / C) / denom if denom > 0 else 0.0
            else:
                s = (float(np.max(r["A3"])) - 1.0 / C) / denom if denom > 0 else 0.0
            if s < tau:
                uses += 1
            total += 1
        r6_rows.append(
            dict(
                selector=sel_name,
                tau_star=tau,
                scope=scope,
                prop_a3=(uses / total) if total else np.nan,
                n_pools=total,
            )
        )

r_selector_df = pd.DataFrame(r6_rows)
print(f"R6 done ({time.time()-t_r6:.2f}s)")

# ---------------------------------------------------------------------------
# R7 robustness
# ---------------------------------------------------------------------------
t_r7 = time.time()
Xa3_primary_l1 = npz_metric_scope(df_hold, "PRIMARY", "A3", None, "l1")
Xp5_primary_l1 = npz_metric_scope(df_hold, "PRIMARY", "P5", None, "l1")
Xt1_primary_l1 = npz_metric_scope(df_hold, "PRIMARY", "T1", None, "l1")
D_p5 = Xa3_primary_l1 - Xp5_primary_l1
D_t1 = Xa3_primary_l1 - Xt1_primary_l1

r7_rows = []
for comp, D in [("A3-P5", D_p5), ("A3-T1", D_t1)]:
    for task in TASKS:
        idxs = [i for i, g in enumerate(GRIDS_PRIMARY) if g[0] == task]
        X_sub = D[idxs, :]
        mean = float(np.nanmean(X_sub))
        lo, hi = boot(X_sub)
        r7_rows.append(dict(comparison=comp, level="task", task=task, mean=mean, lo=lo, hi=hi))

    for task in TASKS:
        idxs = [i for i, g in enumerate(GRIDS_PRIMARY) if g[0] != task]
        mean = float(np.nanmean(D[idxs, :]))
        r7_rows.append(
            dict(comparison=comp, level="leave_one", task=task, mean=mean, lo=np.nan, hi=np.nan)
        )

    task_D = {}
    for task in TASKS:
        idxs = [i for i, g in enumerate(GRIDS_PRIMARY) if g[0] == task]
        task_D[task] = D[idxs, :]

    rng = np.random.default_rng(1)
    stats = []
    for _ in range(2000):
        t_idx = rng.integers(0, len(TASKS), len(TASKS))
        vals = []
        for ti in t_idx:
            task = TASKS[ti]
            si = rng.integers(0, len(SEEDS_HOLD), len(SEEDS_HOLD))
            vals.append(float(np.nanmean(task_D[task][:, si])))
        stats.append(float(np.mean(vals)))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    mean = float(np.nanmean(D))
    r7_rows.append(dict(comparison=comp, level="two_level", task="ALL", mean=mean, lo=lo, hi=hi))

r_robust_df = pd.DataFrame(r7_rows)
print(f"R7 done ({time.time()-t_r7:.2f}s)")

# ---------------------------------------------------------------------------
# R8 downstream regret
# ---------------------------------------------------------------------------
t_r8 = time.time()
R8_METHODS = ["A3", "P5", "T1", "P3", "P0"]
R8_REGRET_METRICS = [("nll", "regret_nll"), ("acc", "regret_acc"), ("bacc", "bacc_diff")]


def pivot_metric(metric):
    return rows_hold.pivot(index=pool_keys, columns="method", values=metric).reset_index()


r8_rows = []
for scope in ["PRIMARY", "STRONG"]:
    grids_scope = GRIDS[scope]
    for base_metric, out_metric in R8_REGRET_METRICS:
        w = pivot_metric(base_metric)
        temp_a3 = w.copy()
        temp_a3["value"] = w["A3"] - w["Oracle"]
        Xa3 = aggregate_pool_values(temp_a3[pool_keys + ["value"]], grids_scope)
        for method in R8_METHODS:
            temp = w.copy()
            temp["value"] = w[method] - w["Oracle"]
            X = aggregate_pool_values(temp[pool_keys + ["value"]], grids_scope)
            mean = float(np.nanmean(X))
            D = X - Xa3
            delta = float(np.nanmean(D))
            lo, hi = boot(D)
            wins = int(np.nansum(np.nanmean(X, axis=1) < np.nanmean(Xa3, axis=1)))
            r8_rows.append(
                dict(
                    method=method,
                    scope=scope,
                    metric=out_metric,
                    mean=mean,
                    delta=delta,
                    lo=lo,
                    hi=hi,
                    wins=wins,
                )
            )

    # L1 distance to Uniform
    Xa3 = npz_metric_scope(df_hold, scope, "A3", None, "l1_to_uniform")
    for method in R8_METHODS:
        if method == "P0":
            X = np.zeros_like(Xa3)
        else:
            X = npz_metric_scope(df_hold, scope, method, None, "l1_to_uniform")
        mean = float(np.nanmean(X))
        D = X - Xa3
        delta = float(np.nanmean(D))
        lo, hi = boot(D)
        wins = int(np.nansum(np.nanmean(X, axis=1) < np.nanmean(Xa3, axis=1)))
        r8_rows.append(
            dict(
                method=method,
                scope=scope,
                metric="l1_to_uniform",
                mean=mean,
                delta=delta,
                lo=lo,
                hi=hi,
                wins=wins,
            )
        )

r_regret_df = pd.DataFrame(r8_rows)
print(f"R8 done ({time.time()-t_r8:.2f}s)")

# ---------------------------------------------------------------------------
# R9 misc + bins CI
# ---------------------------------------------------------------------------
t_r9 = time.time()
w_l1 = pivot_metric("l1")

misc_rows = []
# EM hit proportions
for seed_range_label, sub_data in [("HOLD", df_hold), ("DEVHOLD", df)]:
    for hit_field in ["hit_P3", "hit_P4", "hit_P5", "hit_LRpca"]:
        method_short = hit_field.replace("hit_", "")
        for task in ["ALL"] + TASKS:
            tsub = sub_data if task == "ALL" else sub_data[sub_data["task"] == task]
            val = float(tsub[hit_field].mean())
            misc_rows.append(
                dict(
                    item=f"hit_ratio_{seed_range_label}",
                    task=task,
                    scenario="ALL",
                    method=method_short,
                    value=val,
                    lo=np.nan,
                    hi=np.nan,
                    n=len(tsub),
                )
            )

# unique image proportion
for task in TASKS:
    for scen in SCENARIOS:
        sub = df_hold[(df_hold["task"] == task) & (df_hold["scenario"] == scen)]
        if len(sub) == 0:
            continue
        misc_rows.append(
            dict(
                item="uniq_mean",
                task=task,
                scenario=scen,
                method="",
                value=float(sub["uniq"].mean()),
                lo=np.nan,
                hi=np.nan,
                n=len(sub),
            )
        )
        misc_rows.append(
            dict(
                item="uniq_min",
                task=task,
                scenario=scen,
                method="",
                value=float(sub["uniq"].min()),
                lo=np.nan,
                hi=np.nan,
                n=len(sub),
            )
        )

# TrainFreq by scenario
for scen in SCENARIOS:
    grids_scen = [(t, k, scen) for t in TASKS for k in KS]
    temp = w_l1.copy()
    temp["value"] = w_l1["TrainFreq"]
    X = aggregate_pool_values(temp[pool_keys + ["value"]], grids_scen)
    misc_rows.append(
        dict(
            item="TrainFreq_L1",
            task="ALL",
            scenario=scen,
            method="TrainFreq",
            value=float(np.nanmean(X)),
            lo=np.nan,
            hi=np.nan,
            n=len(grids_scen),
        )
    )

# CovEM vs A3
for scope_name, grids_scope in [("STRONG", GRIDS_STRONG), ("PRIMARY", GRIDS_PRIMARY)]:
    temp_cov = w_l1.copy()
    temp_cov["value"] = w_l1["CovEM"]
    Xcov = aggregate_pool_values(temp_cov[pool_keys + ["value"]], grids_scope)

    temp_a3 = w_l1.copy()
    temp_a3["value"] = w_l1["A3"]
    Xa3 = aggregate_pool_values(temp_a3[pool_keys + ["value"]], grids_scope)

    D = Xcov - Xa3
    point = float(np.nanmean(D))
    lo, hi = boot(D)

    misc_rows.append(
        dict(
            item="CovEM_L1",
            task="ALL",
            scenario=scope_name,
            method="CovEM",
            value=float(np.nanmean(Xcov)),
            lo=np.nan,
            hi=np.nan,
            n=len(grids_scope),
        )
    )
    misc_rows.append(
        dict(
            item="A3_L1",
            task="ALL",
            scenario=scope_name,
            method="A3",
            value=float(np.nanmean(Xa3)),
            lo=np.nan,
            hi=np.nan,
            n=len(grids_scope),
        )
    )
    misc_rows.append(
        dict(
            item="CovEM_A3_diff",
            task="ALL",
            scenario=scope_name,
            method="CovEM-A3",
            value=point,
            lo=lo,
            hi=hi,
            n=len(grids_scope),
        )
    )

r_misc_df = pd.DataFrame(misc_rows)

# R9 bins CI
w_l1_keys = w_l1[pool_keys + ["A3", "P5", "T1"]].rename(
    columns={"A3": "l1_A3", "P5": "l1_P5", "T1": "l1_T1"}
)

npz_s1 = df_hold[df_hold["scenario"].isin(S1_SCENARIOS)].copy()
npz_s1["A3_l1"] = npz_s1.apply(
    lambda r: float(np.sum(np.abs(np.asarray(r["A3"]) - np.asarray(r["pi_true"])))), axis=1
)
npz_s1["bin"] = npz_s1.apply(
    lambda r: max_bin_from_m(float(np.max(np.asarray(r["pi_true"]))), r["C"]),
    axis=1,
)

merged_s1 = npz_s1.merge(w_l1_keys, on=pool_keys, how="left")
max_abs_l1_diff = float((merged_s1["A3_l1"] - merged_s1["l1_A3"]).abs().max())
assert max_abs_l1_diff < 1e-9, f"npz vs rows A3 L1 mismatch: {max_abs_l1_diff}"
ASSERTIONS.append(
    f"npz A3 L1 matches rows l1 for S1 pools (max abs diff {max_abs_l1_diff:.3g} < 1e-9)"
)

merged_s1["d_P5"] = merged_s1["l1_A3"] - merged_s1["l1_P5"]
merged_s1["d_T1"] = merged_s1["l1_A3"] - merged_s1["l1_T1"]


def bootstrap_bin_diff(merged, diff_col, bin_no, B=2000):
    bin_df = merged[merged["bin"] == bin_no]
    groups = []
    for _, gdf in bin_df.groupby(["task", "K", "scenario"]):
        seed_dict = {}
        for seed, sdf in gdf.groupby("seed"):
            seed_dict[int(seed)] = sdf[diff_col].tolist()
        groups.append(seed_dict)

    if not groups:
        return np.nan, np.nan

    seeds_sorted = sorted(merged["seed"].unique())
    rng = np.random.default_rng(0)
    stats = []
    n_seeds = len(seeds_sorted)
    for _ in range(B):
        idx = rng.integers(0, n_seeds, n_seeds)
        group_means = []
        for seed_dict in groups:
            vals = []
            for si in idx:
                seed = seeds_sorted[si]
                if seed in seed_dict:
                    vals.extend(seed_dict[seed])
            if vals:
                group_means.append(float(np.mean(vals)))
        if group_means:
            stats.append(float(np.mean(group_means)))
        else:
            stats.append(np.nan)
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


bins_ci_rows = []
for bin_no in range(1, 6):
    for comp, diff_col in [("A3-P5", "d_P5"), ("A3-T1", "d_T1")]:
        bin_df = merged_s1[merged_s1["bin"] == bin_no]
        group_means = bin_df.groupby(["task", "K", "scenario"])[diff_col].mean()
        point = float(group_means.mean())
        n_groups = int(len(group_means))
        lo, hi = bootstrap_bin_diff(merged_s1, diff_col, bin_no)
        bins_ci_rows.append(
            dict(bin=bin_no, comparison=comp, mean=point, lo=lo, hi=hi, n_groups=n_groups)
        )

r_bins_ci_df = pd.DataFrame(bins_ci_rows)
print(f"R9 done ({time.time()-t_r9:.2f}s)")

# ---------------------------------------------------------------------------
# write CSVs
# ---------------------------------------------------------------------------
t_write = time.time()
out_dfs = {
    "r_dev_selection.csv": dev_selection_df,
    "r_table.csv": r_table_df,
    "r_strata.csv": r_strata_df,
    "r_shrink_sweep.csv": r_shrink_sweep_df,
    "r_slope.csv": r_slope_df,
    "r_bias.csv": r_bias_df[
        ["type", "task", "scenario", "bin", "method", "mean_bias", "n_groups", "n_pools"]
    ],
    "r_selector.csv": r_selector_df,
    "r_robust.csv": r_robust_df,
    "r_regret.csv": r_regret_df,
    "r_misc.csv": r_misc_df,
    "r_bins_ci.csv": r_bins_ci_df,
}
for name, dfo in out_dfs.items():
    dfo.to_csv(OUT / name, index=False)
print(f"CSV writing done ({time.time()-t_write:.2f}s)")

# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
t_report = time.time()


def df_to_markdown(dfo, digits=4):
    dfo = dfo.copy()
    for col in dfo.columns:
        if pd.api.types.is_numeric_dtype(dfo[col]):
            dfo[col] = dfo[col].map(lambda x: f"{x:.{digits}f}" if pd.notnull(x) else "")
        else:
            dfo[col] = dfo[col].astype(str)
    cols = list(dfo.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in dfo.iterrows():
        lines.append("| " + " | ".join(str(x) for x in row.tolist()) + " |")
    return "\n".join(lines)


md_parts = []
md_parts.append("# A3 revision R analysis\n")
md_parts.append("## Selection\n")
md_parts.append(f"- lambda* (DEV PRIMARY) = {lambda_star:.4f}\n")
md_parts.append(f"- lambda*_all (DEV ALL) = {lambda_star_all:.4f}\n")
md_parts.append(f"- a* (DEV PRIMARY) = {a_star}\n")
md_parts.append(f"- tau*_P5 (DEV ALL) = {tau_star_p5:.4f}\n")
md_parts.append(f"- tau*_A3 (DEV ALL) = {tau_star_a3:.4f}\n")
md_parts.append("\n## Assertions\n")
for a in ASSERTIONS:
    md_parts.append(f"- {a}\n")
for name in out_dfs:
    md_parts.append(f"\n## {name}\n")
    md_parts.append(df_to_markdown(out_dfs[name]))
    md_parts.append("\n")

with open(OUT / "r_analysis.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_parts))

report_json = {
    "selection": {
        "lambda_star": lambda_star,
        "lambda_star_all": lambda_star_all,
        "a_star": a_star,
        "tau_star_P5": tau_star_p5,
        "tau_star_A3": tau_star_a3,
    },
    "assertions": ASSERTIONS,
    "tables": {},
}
for name, dfo in out_dfs.items():
    report_json["tables"][name] = json.loads(dfo.to_json(orient="records"))

with open(OUT / "r_analysis.json", "w", encoding="utf-8") as f:
    json.dump(report_json, f, indent=2)

print(f"Report writing done ({time.time()-t_report:.2f}s)")
print(f"Total elapsed: {time.time()-t_start:.2f}s")
