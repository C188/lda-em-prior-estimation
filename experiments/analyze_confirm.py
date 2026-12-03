"""Confirmation run analysis (frozen protocol).

Usage:
    python -m experiments.analyze_confirm
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments import config
else:
    from . import config

OUT = config.CONFIRM_SUMMARY_DIR
OUT.mkdir(parents=True, exist_ok=True)
rows_dir = config.CONFIRM_ROWS_DIR

# ---------- read ----------
files = sorted(rows_dir.glob("rows_*.csv"))
assert files, f"no rows files in {rows_dir}"
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

TASKS = ["pneumonia", "breast", "retina", "derma", "blood", "organc"]
KS = [5, 10]
SCEN = ["S0", "S1a1"]
CELLS = [(t, k, s) for t in TASKS for k in KS for s in SCEN]
DESC_CELLS = [(t, k, "S1a0.3") for t in TASKS for k in KS]
MCOLS = ["l1", "ae", "kld", "acc", "bacc", "nll"]

# ---------- seed assertion ----------
_allowed = set(range(35, 65))
_actual_seeds = set(d.seed.unique())
assert _actual_seeds <= _allowed, f"unexpected seeds: {sorted(_actual_seeds - _allowed)}"

seed_counts = d.groupby(["task", "K"]).seed.nunique().reset_index()
print("Seed count per (task, K):")
print(seed_counts.to_string(index=False))
print("Total rows:", len(d))
assert (seed_counts.seed == 30).all(), f"seed count not 30: {seed_counts.to_dict()}"
seed_count_dict = {
    f"{row.task}_K{row.K}": int(row.seed) for row in seed_counts.itertuples()
}

# ---------- seedm: first average over draw (possibly over n), then over draw per seed ----------
draw_avg = d.groupby(["task", "K", "scenario", "method", "seed", "draw"])[MCOLS].mean().reset_index()
seedm = draw_avg.groupby(["task", "K", "scenario", "method", "seed"])[MCOLS].mean().reset_index()

rng = np.random.default_rng(0)


def filter_cells(data, cells):
    cell_df = pd.DataFrame(cells, columns=["task", "K", "scenario"])
    return data.merge(cell_df, on=["task", "K", "scenario"], how="inner")


def cell_mean(method, col, cells):
    sub = filter_cells(seedm, cells)
    vals = sub[sub.method == method].groupby(["task", "K", "scenario"])[col].mean()
    assert len(vals) == len(cells), f"{method} {col}: {len(vals)} cells != {len(cells)}"
    return vals


def compare_pair(a, b, col, cells=CELLS, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    sub = filter_cells(seedm, cells)

    def values(m):
        return sub[sub.method == m].set_index(["task", "K", "scenario", "seed"])[col]

    va, vb = values(a), values(b)
    assert va.notna().all(), f"{a} {col} contains NaN/missing values"
    assert vb.notna().all(), f"{b} {col} contains NaN/missing values"

    diff = va - vb
    per_seed = diff.groupby("seed").mean().sort_index()
    assert len(per_seed) == 30, f"{a}-{b} {col}: {len(per_seed)} seeds"
    assert per_seed.notna().all(), f"{a}-{b} {col}: NaN per-seed difference"

    point_seed = float(per_seed.mean())

    ca = cell_mean(a, col, cells)
    cb = cell_mean(b, col, cells)
    cell_diff = ca - cb
    point_cell = float(cell_diff.mean())
    assert abs(point_seed - point_cell) < 1e-9, (point_seed, point_cell)

    lower_better = col in ("l1", "nll")
    wins = int((ca < cb).sum()) if lower_better else int((ca > cb).sum())

    n = len(per_seed)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        boot.append(float(per_seed.iloc[idx].mean()))
    lo, hi = np.percentile(boot, [2.5, 97.5])

    return {
        "a": a,
        "b": b,
        "metric": col,
        "cells": len(cells),
        "point": point_seed,
        "point_cell": point_cell,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "wins": wins,
        "direction": "lower-better" if lower_better else "higher-better",
    }


# ---------- frozen-protocol comparisons ----------
comp_specs = [
    ("main_l1_A3_P5", "A3", "P5", "l1"),
    ("l1_A3_T1", "A3", "T1", "l1"),
    ("nll_A3_P5", "A3", "P5", "nll"),
    ("acc_A3_P5", "A3", "P5", "acc"),
    ("bacc_A3_P5", "A3", "P5", "bacc"),
    ("nll_A3_T1own", "A3", "T1own", "nll"),
    ("acc_A3_T1own", "A3", "T1own", "acc"),
    ("bacc_A3_T1own", "A3", "T1own", "bacc"),
    ("l1_A3_CovEM", "A3", "CovEM", "l1"),
    ("nll_A3_CovEM", "A3", "CovEM", "nll"),
]
comps = {}
for cid, a, b, col in comp_specs:
    comps[cid] = compare_pair(a, b, col, CELLS, rng)

desc_main = compare_pair("A3", "P5", "l1", DESC_CELLS, rng)

# ---------- outcome ----------
main_l1 = comps["main_l1_A3_P5"]
nll_p5 = comps["nll_A3_P5"]

ca_l1 = cell_mean("A3", "l1", CELLS)
cp5_l1 = cell_mean("P5", "l1", CELLS)
ct1_l1 = cell_mean("T1", "l1", CELLS)
ca_nll = cell_mean("A3", "nll", CELLS)
cp5_nll = cell_mean("P5", "nll", CELLS)
ct1own_nll = cell_mean("T1own", "nll", CELLS)

stop_l1_p5 = bool((ca_l1 >= cp5_l1).all())
stop_nll_p5 = bool((ca_nll >= cp5_nll).all())
stop_l1_t1 = bool((ca_l1 >= ct1_l1).all())
stop_nll_t1own = bool((ca_nll >= ct1own_nll).all())
stop_a = stop_l1_p5 and stop_nll_p5 and stop_l1_t1 and stop_nll_t1own

if main_l1["ci_hi"] < 0:
    outcome = "L1_better"
elif nll_p5["ci_hi"] < 0 and nll_p5["wins"] >= 13:
    outcome = "NLL_better"
elif stop_a:
    outcome = "STOP_a"
else:
    outcome = "mixed"

# ---------- 24-cell average L1 ranking ----------
sub24 = filter_cells(seedm, CELLS)
ranking = {}
for m in sub24.method.unique():
    vals = sub24[sub24.method == m].groupby(["task", "K", "scenario"])["l1"].mean()
    if len(vals) == len(CELLS) and vals.notna().all():
        ranking[m] = float(vals.mean())
ranking_sorted = sorted(ranking.items(), key=lambda kv: kv[1])

# ---------- per-task summary table ----------
task_rows = []
for t in TASKS:
    row = {"task": t}
    for mm in ["A3", "P5", "T1"]:
        row[f"{mm}_l1"] = float(sub24[(sub24.task == t) & (sub24.method == mm)]["l1"].mean())
    for mm in ["A3", "P5", "T1own"]:
        for col in ["nll", "acc"]:
            row[f"{mm}_{col}"] = float(sub24[(sub24.task == t) & (sub24.method == mm)][col].mean())
    task_rows.append(row)

# ---------- JSON ----------
result = {
    "seed_subset_ok": bool(_actual_seeds <= _allowed),
    "seed_counts": seed_count_dict,
    "total_rows": int(len(d)),
    "outcome": outcome,
    "comparisons": comps,
    "S1a0.3_main_l1": desc_main,
    "l1_ranking": dict(ranking_sorted),
    "task_table": task_rows,
    "stop_conditions": {
        "l1_not_better_than_P5_all_cells": stop_l1_p5,
        "nll_not_better_than_P5_all_cells": stop_nll_p5,
        "l1_not_better_than_T1_all_cells": stop_l1_t1,
        "nll_not_better_than_T1own_all_cells": stop_nll_t1own,
    },
}
with open(OUT / "confirm.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

# ---------- Markdown ----------
md = []
md.append("# Confirmation Run Analysis (LDA-EM / A3)")
md.append("")
md.append("## Summary")
md.append(f"- Seeds subset of 35-64: {result['seed_subset_ok']}")
md.append(f"- Total rows: {result['total_rows']}")
md.append("")
md.append("| task | K | seeds |")
md.append("|---|---:|---:|")
for row in seed_counts.itertuples():
    md.append(f"| {row.task} | {row.K} | {row.seed} |")
md.append("")
md.append("## Primary Comparisons (Frozen Protocol)")
md.append("| comparison | metric | point | 95% CI lo | 95% CI hi | cell wins |")
md.append("|---|---|---:|---:|---:|---:|")

comp_labels = {
    "main_l1_A3_P5": "A3 vs P5 l1",
    "l1_A3_T1": "A3 vs T1 l1",
    "nll_A3_P5": "A3 vs P5 nll",
    "acc_A3_P5": "A3 vs P5 acc",
    "bacc_A3_P5": "A3 vs P5 bacc",
    "nll_A3_T1own": "A3 vs T1own nll",
    "acc_A3_T1own": "A3 vs T1own acc",
    "bacc_A3_T1own": "A3 vs T1own bacc",
    "l1_A3_CovEM": "A3 vs CovEM l1",
    "nll_A3_CovEM": "A3 vs CovEM nll",
}
for cid, c in comps.items():
    md.append(
        f"| {comp_labels.get(cid, cid)} | {c['metric']} | {c['point']:.4f} | "
        f"{c['ci_lo']:.4f} | {c['ci_hi']:.4f} | {c['wins']}/{c['cells']} |"
    )

md.append("")
md.append("## Protocol Outcome")
md.append(f"- outcome: {outcome}")
md.append("")
md.append("## 24-Cell Mean L1 Ranking")
md.append("| rank | method | mean L1 |")
md.append("|---:|---|---:|")
for i, (m, v) in enumerate(ranking_sorted, 1):
    md.append(f"| {i} | {m} | {v:.4f} |")

md.append("")
md.append("## Per-Task Summary (Averaged over K and S0/S1a1)")
md.append("| task | A3_l1 | P5_l1 | T1_l1 | A3_nll | P5_nll | T1own_nll | A3_acc | P5_acc | T1own_acc |")
md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for row in task_rows:
    md.append(
        f"| {row['task']} | {row['A3_l1']:.4f} | {row['P5_l1']:.4f} | "
        f"{row['T1_l1']:.4f} | {row['A3_nll']:.4f} | {row['P5_nll']:.4f} | "
        f"{row['T1own_nll']:.4f} | {row['A3_acc']:.4f} | {row['P5_acc']:.4f} | "
        f"{row['T1own_acc']:.4f} |"
    )

md.append("")
md.append("## S1a0.3 Primary Comparison (Descriptive)")
md.append("| comparison | metric | point | 95% CI lo | 95% CI hi | cell wins |")
md.append("|---|---|---:|---:|---:|---:|")
c = desc_main
md.append(
    f"| A3 vs P5 l1 | l1 | {c['point']:.4f} | {c['ci_lo']:.4f} | "
    f"{c['ci_hi']:.4f} | {c['wins']}/{c['cells']} |"
)

md_text = "\n".join(md)
with open(OUT / "confirm.md", "w", encoding="utf-8") as f:
    f.write(md_text)

print("\n" + md_text)
