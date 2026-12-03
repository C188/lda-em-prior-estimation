#!/usr/bin/env python
"""Downstream regret analysis R11 (frozen protocol).

Usage:
    python -m experiments.analyze_downstream
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
TASKS = ["pneumonia", "breast", "retina", "derma", "blood", "organc"]
KS = [5, 10]
SEEDS_HOLD = list(range(35, 65))
SCENARIOS = ["S0", "S1a1", "S1a0.3"]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments import config
else:
    from . import config

D_ROWS_DIR = config.DOWNSTREAM_ROWS_DIR
D_ANALYSIS_DIR = config.DOWNSTREAM_SUMMARY_DIR

METHODS = [
    "P0",
    "A3",
    "P5",
    "P5map_a1",
    "P5map_a5",
    "P5map_a20",
    "P5map_a50",
    "Shrink_0.90",
    "Shrink_0.95",
]

GRIDS_PRIMARY = [(t, k, s) for t in TASKS for k in KS for s in ["S0", "S1a1"]]
GRIDS_STRONG = [(t, k, "S1a0.3") for t in TASKS for k in KS]
GRIDS = {"PRIMARY": GRIDS_PRIMARY, "STRONG": GRIDS_STRONG}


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


# ---------------------------------------------------------------------------
# read and check d_run CSV files
# ---------------------------------------------------------------------------
t_start = time.time()
print("Checking d_run CSV files...")
dfs = []
for task in TASKS:
    for K in KS:
        for seed in SEEDS_HOLD:
            f = D_ROWS_DIR / f"d_{task}_K{K}_s{seed}.csv"
            assert f.exists(), f"missing d_run CSV: {f}"
            dfs.append(pd.read_csv(f))

df = pd.concat(dfs, ignore_index=True)
print(f"Loaded {len(df)} rows from {len(dfs)} files. ({time.time()-t_start:.2f}s)")

required_cols = {"task", "K", "seed", "scenario", "draw", "method", "n", "nll", "acc", "bacc"}
missing = required_cols - set(df.columns)
assert not missing, f"Missing columns: {missing}"

# ---------------------------------------------------------------------------
# compute regret per pool
# ---------------------------------------------------------------------------
oracle = df[df["method"] == "Oracle"].copy()
oracle = oracle.rename(columns={"nll": "oracle_nll", "acc": "oracle_acc", "bacc": "oracle_bacc"})
key_cols = ["task", "K", "seed", "scenario", "draw"]
df = df.merge(oracle[key_cols + ["oracle_nll", "oracle_acc", "oracle_bacc"]], on=key_cols, how="left")
df["regret_nll"] = df["nll"] - df["oracle_nll"]
df["regret_acc"] = df["acc"] - df["oracle_acc"]
df["bacc_diff"] = df["bacc"] - df["oracle_bacc"]


def aggregate_matrix(grids, metric, method):
    """Return matrix [n_grids, n_seeds] of draw-averaged metric for a given method."""
    grids_set = set(grids)
    grid_list = list(grids)
    grid_idx = {g: i for i, g in enumerate(grid_list)}
    seed_idx = {s: i for i, s in enumerate(SEEDS_HOLD)}
    X = np.full((len(grid_list), len(SEEDS_HOLD)), np.nan)

    sub = df[df["method"] == method]
    sub = sub[sub.apply(lambda r: (r["task"], r["K"], r["scenario"]) in grids_set, axis=1)]
    if len(sub) == 0:
        return X
    g = sub.groupby(["task", "K", "scenario", "seed"])[metric].mean().reset_index()
    for _, row in g.iterrows():
        grid = (row["task"], row["K"], row["scenario"])
        if grid in grid_idx:
            X[grid_idx[grid], seed_idx[row["seed"]]] = row[metric]
    return X


def compute_stats(X, Xbase, metric):
    mean = float(np.nanmean(X))
    D = X - Xbase
    delta = float(np.nanmean(D))
    lo, hi = boot(D)
    means_method = np.nanmean(X, axis=1)
    means_base = np.nanmean(Xbase, axis=1)
    if metric == "regret_nll":
        wins = int(np.nansum(means_method < means_base))
    else:  # regret_acc, bacc_diff: larger is better
        wins = int(np.nansum(means_method > means_base))
    return mean, delta, lo, hi, wins


# ---------------------------------------------------------------------------
# main comparison (method vs A3) and special (P5map_a5 vs P5)
# ---------------------------------------------------------------------------
result_rows = []
for scope_name, grids_scope in GRIDS.items():
    for metric in ["regret_nll", "regret_acc", "bacc_diff"]:
        Xa3 = aggregate_matrix(grids_scope, metric, "A3")
        for method in METHODS:
            X = aggregate_matrix(grids_scope, metric, method)
            mean, delta, lo, hi, wins = compute_stats(X, Xa3, metric)
            result_rows.append({
                "scope": scope_name,
                "metric": metric,
                "method": method,
                "comparison": "vs_A3",
                "mean": mean,
                "delta": delta,
                "lo": lo,
                "hi": hi,
                "wins": wins,
            })
        # special P5map_a5 vs P5
        X_a5 = aggregate_matrix(grids_scope, metric, "P5map_a5")
        X_p5 = aggregate_matrix(grids_scope, metric, "P5")
        mean_a5 = float(np.nanmean(X_a5))
        D = X_a5 - X_p5
        delta = float(np.nanmean(D))
        lo, hi = boot(D)
        means_a5 = np.nanmean(X_a5, axis=1)
        means_p5 = np.nanmean(X_p5, axis=1)
        if metric == "regret_nll":
            wins = int(np.nansum(means_a5 < means_p5))
        else:
            wins = int(np.nansum(means_a5 > means_p5))
        result_rows.append({
            "scope": scope_name,
            "metric": metric,
            "method": "P5map_a5",
            "comparison": "vs_P5",
            "mean": mean_a5,
            "delta": delta,
            "lo": lo,
            "hi": hi,
            "wins": wins,
        })

main_df = pd.DataFrame(result_rows)

# ---------------------------------------------------------------------------
# per-K analysis on PRIMARY (regret_nll only)
# ---------------------------------------------------------------------------
k_rows = []
for K in KS:
    grids_k = [(t, K, s) for t in TASKS for s in ["S0", "S1a1"]]
    Xa3 = aggregate_matrix(grids_k, "regret_nll", "A3")
    Xp5 = aggregate_matrix(grids_k, "regret_nll", "P5")
    Xa5 = aggregate_matrix(grids_k, "regret_nll", "P5map_a5")
    mean_a3 = float(np.nanmean(Xa3))
    mean_p5 = float(np.nanmean(Xp5))
    mean_a5 = float(np.nanmean(Xa5))
    D = Xa5 - Xa3
    delta = float(np.nanmean(D))
    lo, hi = boot(D)
    k_rows.append({
        "K": K,
        "metric": "regret_nll",
        "A3_mean": mean_a3,
        "P5_mean": mean_p5,
        "P5map_a5_mean": mean_a5,
        "P5map_a5_minus_A3": delta,
        "lo": lo,
        "hi": hi,
    })

k_df = pd.DataFrame(k_rows)

# ---------------------------------------------------------------------------
# write CSVs
# ---------------------------------------------------------------------------
D_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# combine main and per-K into one CSV with a 'section' column
main_df = main_df.assign(section="main")
k_df = k_df.assign(section="by_K")
combined = pd.concat([main_df, k_df], ignore_index=True, sort=False)
combined.to_csv(D_ANALYSIS_DIR / "d_regret.csv", index=False)

# ---------------------------------------------------------------------------
# markdown report
# ---------------------------------------------------------------------------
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
md_parts.append("# D regression analysis (R11)\n")
md_parts.append(f"- Loaded {len(df)} pool rows from {len(dfs)} d_run CSV files.\n")
md_parts.append(f"- Seeds: {SEEDS_HOLD[0]}..{SEEDS_HOLD[-1]}, tasks: {len(TASKS)}, K: {KS}\n")

md_parts.append("\n## Main regret comparisons\n")
md_parts.append(df_to_markdown(main_df))
md_parts.append("\n## Per-K regret_nll on PRIMARY\n")
md_parts.append(df_to_markdown(k_df))

with open(D_ANALYSIS_DIR / "d_analysis.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_parts))

print(f"d_analyze finished: {time.time()-t_start:.2f}s")
