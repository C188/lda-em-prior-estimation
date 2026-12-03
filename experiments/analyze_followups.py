"""Follow-up experiments E1-E6 analysis (frozen protocol).

Usage:
    python -m experiments.analyze_followups
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments import config
    from experiments.methods import norm_prior
else:
    from . import config
    from .methods import norm_prior

TASKS = ["pneumonia", "breast", "retina", "derma", "blood", "organc"]
KS = [5, 10]
KS_ALL = [5, 10, 20]
SCEN = ["S0", "S1a1"]
CELLS = [(t, k, s) for t in TASKS for k in KS for s in SCEN]
MCOLS = ["l1", "ae", "kld", "acc", "bacc", "nll"]
SEEDS = list(range(35, 65))

FEATS = config.FEATS_DIR
OUT = config.FOLLOWUP_SUMMARY_DIR
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# read
# ----------------------------------------------------------------------------
new_files = sorted(config.FOLLOWUP_ROWS_DIR.glob("rows_*.csv"))
assert new_files, f"no followup row files in {config.FOLLOWUP_ROWS_DIR}"
new_raw = pd.concat([pd.read_csv(f) for f in new_files], ignore_index=True)

extra_files = sorted(config.FOLLOWUP_ROWS_DIR.glob("extra_*.csv"))
assert extra_files, f"no extra files in {config.FOLLOWUP_ROWS_DIR}"
extra = pd.concat([pd.read_csv(f) for f in extra_files], ignore_index=True)

conf_files = sorted(config.CONFIRM_ROWS_DIR.glob("rows_*.csv"))
assert conf_files, f"no confirm row files in {config.CONFIRM_ROWS_DIR}"
confirm_raw = pd.concat([pd.read_csv(f) for f in conf_files], ignore_index=True)

cal_files = sorted(config.FOLLOWUP_CALIB_DIR.glob("calib_*.csv"))
assert cal_files, f"no calib files in {config.FOLLOWUP_CALIB_DIR}"
cal_raw = pd.concat([pd.read_csv(f) for f in cal_files], ignore_index=True)

# ----------------------------------------------------------------------------
# running checks
# ----------------------------------------------------------------------------
new_seed_counts = new_raw.groupby(["task", "K"]).seed.nunique().reset_index()
for t in TASKS:
    for k in KS_ALL:
        sub = new_seed_counts[(new_seed_counts.task == t) & (new_seed_counts.K == k)]
        assert len(sub) == 1, f"missing new rows for {t} K{k}"
        assert int(sub.iloc[0].seed) == 30, f"{t} K{k} does not have 30 seeds"

extra_sub = extra[extra.K.isin([5, 10])]
assert extra_sub.check_maxdiff.notna().all(), "check_maxdiff missing for K=5,10"
max_check = float(extra_sub.check_maxdiff.max())
assert max_check <= 1e-9, f"check_maxdiff > 1e-9: {max_check}"

# ----------------------------------------------------------------------------
# seed-level means
# ----------------------------------------------------------------------------
draw_avg_new = new_raw.groupby(["task", "K", "scenario", "method", "seed", "draw"])[MCOLS].mean().reset_index()
seedm_new = draw_avg_new.groupby(["task", "K", "scenario", "method", "seed"])[MCOLS].mean().reset_index()

draw_avg_conf = confirm_raw.groupby(["task", "K", "scenario", "method", "seed", "draw"])[MCOLS].mean().reset_index()
seedm_conf = draw_avg_conf.groupby(["task", "K", "scenario", "method", "seed"])[MCOLS].mean().reset_index()

seedm_all = pd.concat([seedm_new, seedm_conf], ignore_index=True)
seedm_all = seedm_all.drop_duplicates(
    subset=["task", "K", "scenario", "method", "seed"], keep="first"
).reset_index(drop=True)


def filter_cells(data, cells):
    cell_df = pd.DataFrame(cells, columns=["task", "K", "scenario"])
    return data.merge(cell_df, on=["task", "K", "scenario"], how="inner")


def cell_mean(method, col, cells, seedm=seedm_all):
    sub = filter_cells(seedm, cells)
    vals = sub[sub.method == method].groupby(["task", "K", "scenario"])[col].mean()
    assert len(vals) == len(cells), f"{method} {col}: {len(vals)} cells != {len(cells)}"
    return vals


def compare_pair(a, b, col, cells=CELLS):
    rng = np.random.default_rng(0)
    sub = filter_cells(seedm_all, cells)

    def values(m):
        return sub[sub.method == m].set_index(["task", "K", "scenario", "seed"])[col]

    va, vb = values(a), values(b)
    assert va.notna().all(), f"{a} {col} contains NaN"
    assert vb.notna().all(), f"{b} {col} contains NaN"

    diff = va - vb
    per_seed = diff.groupby("seed").mean().sort_index()
    assert len(per_seed) == 30, f"{a}-{b} {col}: {len(per_seed)} seeds"

    point = float(per_seed.mean())

    ca = cell_mean(a, col, cells)
    cb = cell_mean(b, col, cells)
    cell_diff = ca - cb
    point_cell = float(cell_diff.mean())

    lower_better = col in ("l1", "nll")
    wins = int((ca < cb).sum()) if lower_better else int((ca > cb).sum())

    n = len(per_seed)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        boots.append(float(per_seed.iloc[idx].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    return {
        "a": a,
        "b": b,
        "metric": col,
        "point": point,
        "point_cell": point_cell,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "wins": wins,
        "cells": len(cells),
    }


# ----------------------------------------------------------------------------
# E1
# ----------------------------------------------------------------------------
pairs = [
    ("P7", "Q_ACC"),
    ("P8", "Q_PACC"),
    ("P9", "Q_KDEy"),
    ("P10", "Q_HDy"),
    ("P11", "Q_DyS"),
    ("P3", "Q_EMQ"),
    ("P10", "Q_HDy_bin"),
    ("P11", "Q_DyS_bin"),
]

e1_records = []
for a, q in pairs:
    if q.endswith("_bin"):
        tasks = ["pneumonia", "breast"]
        cells = [(t, k, s) for t in tasks for k in KS for s in SCEN]
    else:
        tasks = TASKS
        cells = CELLS

    ca = cell_mean(a, "l1", cells, seedm_new)
    cq = cell_mean(q, "l1", cells, seedm_new)
    self_cell = float(ca.mean())
    q_cell = float(cq.mean())
    diff_cell = self_cell - q_cell
    max_cell_abs = float((ca - cq).abs().max()) if len(ca) else np.nan

    a_raw = new_raw[
        (new_raw.method == a)
        & (new_raw.task.isin(tasks))
        & (new_raw.K.isin(KS))
        & (new_raw.scenario.isin(SCEN))
    ][["task", "K", "seed", "scenario", "draw", "l1"]].rename(columns={"l1": "l1_self"})

    q_raw = new_raw[
        (new_raw.method == q)
        & (new_raw.task.isin(tasks))
        & (new_raw.K.isin(KS))
        & (new_raw.scenario.isin(SCEN))
    ][["task", "K", "seed", "scenario", "draw", "l1"]].rename(columns={"l1": "l1_q"})

    merged = a_raw.merge(q_raw, on=["task", "K", "seed", "scenario", "draw"], how="inner")
    max_row_abs = float((merged["l1_self"] - merged["l1_q"]).abs().max()) if len(merged) else np.nan
    q_nan = int(q_raw["l1_q"].isna().sum())

    e1_records.append(
        {
            "pair": f"{a} vs {q}",
            "a": a,
            "q": q,
            "cells": len(cells),
            "self_cell_l1": self_cell,
            "quapy_cell_l1": q_cell,
            "diff": diff_cell,
            "max_cell_abs": max_cell_abs,
            "max_row_abs": max_row_abs,
            "quapy_nan": q_nan,
        }
    )

e1_df = pd.DataFrame(e1_records)
e1_df.to_csv(OUT / "e1_quapy.csv", index=False)

# ----------------------------------------------------------------------------
# E2
# ----------------------------------------------------------------------------
app_sel = ["P3", "P4", "P5", "A3", "P7", "P8", "P9"]
app = new_raw[new_raw.scenario == "APP"].copy()
app["app_p"] = (app["app_p"] * 20).round() / 20

app_seed = app.groupby(["task", "K", "method", "seed", "app_p"])[MCOLS].mean().reset_index()
app_method = app_seed.groupby(["task", "K", "method", "app_p"])[MCOLS].mean().reset_index()
app_method = app_method[app_method.method.isin(app_sel)]

a3_app = app[app.method == "A3"][["task", "K", "seed", "app_p", "draw", "l1"]].rename(columns={"l1": "l1_A3"})
p5_app = app[app.method == "P5"][["task", "K", "seed", "app_p", "draw", "l1"]].rename(columns={"l1": "l1_P5"})
app_diff = a3_app.merge(p5_app, on=["task", "K", "seed", "app_p", "draw"], how="inner")
app_diff["diff"] = app_diff["l1_A3"] - app_diff["l1_P5"]
app_diff_summary = app_diff.groupby(["task", "K", "app_p"])["diff"].mean().reset_index()

e2_records = []
for row in app_method.itertuples():
    e2_records.append(
        {
            "task": row.task,
            "K": int(row.K),
            "app_p": float(row.app_p),
            "method": row.method,
            "l1": float(row.l1),
            "nll": float(row.nll),
            "bacc": float(row.bacc),
        }
    )
for row in app_diff_summary.itertuples():
    e2_records.append(
        {
            "task": row.task,
            "K": int(row.K),
            "app_p": float(row.app_p),
            "method": "A3-P5_l1_diff",
            "l1": float(row.diff),
            "nll": np.nan,
            "bacc": np.nan,
        }
    )

e2_df = pd.DataFrame(e2_records)
e2_df.to_csv(OUT / "e2_app.csv", index=False)

# ----------------------------------------------------------------------------
# E3
# ----------------------------------------------------------------------------
features = {}
pi_trainfreq = {}
for t in TASKS:
    z = np.load(FEATS / f"{t}mnist_dinov2.npz")
    ytr = z["y_train"]
    yte = z["y_test"]
    C = int(len(np.unique(ytr)))
    features[t] = {"ytr": ytr, "yte": yte, "C": C}
    pi_trainfreq[t] = norm_prior(np.bincount(ytr, minlength=C) / len(ytr))

pi_records = []
for t in TASKS:
    yte = features[t]["yte"]
    C = features[t]["C"]
    for K in [5, 10]:
        for seed in SEEDS:
            for scenario, alpha in [("S1a1", 1.0), ("S1a0.3", 0.3)]:
                for d in range(20):
                    gg = np.random.default_rng(10000 * seed + 100 * d + (0 if alpha == 1.0 else 1))
                    pi = gg.dirichlet(alpha * np.ones(C))
                    cnt = gg.multinomial(500, pi)
                    for c, k in enumerate(cnt):
                        if k > 0:
                            gg.choice(np.where(yte == c)[0], int(k), replace=True)
                    pi_true = norm_prior(cnt / 500)  # matches run_confirm.py evalpool (floor 1e-6 then renormalize)
                    pi_records.append(
                        {
                            "task": t,
                            "K": K,
                            "seed": seed,
                            "scenario": scenario,
                            "draw": d,
                            "pi_true": pi_true,
                            "alpha": alpha,
                        }
                    )
pi_df_all = pd.DataFrame(pi_records)

conf_tf = confirm_raw[confirm_raw.method == "TrainFreq"][["task", "K", "seed", "scenario", "draw", "l1"]]
_tf = pi_df_all.merge(conf_tf, on=["task", "K", "seed", "scenario", "draw"], how="left")
assert _tf["l1"].notna().all() and len(_tf) == len(pi_df_all), "TrainFreq rows missing"
trainfreq_diffs = [abs(r.l1 - float(np.abs(pi_trainfreq[r.task] - r.pi_true).sum())) for r in _tf.itertuples()]
max_trainfreq_diff = float(max(trainfreq_diffs))
assert max_trainfreq_diff < 1e-9, f"TrainFreq reconstruction mismatch: {max_trainfreq_diff}"

sub_conf_e3 = confirm_raw[
    (confirm_raw.K.isin([5, 10]))
    & (confirm_raw.scenario.isin(["S1a1", "S1a0.3"]))
    & (confirm_raw.method.isin(["A3", "P5", "T1"]))
]
piv_e3 = sub_conf_e3.pivot_table(
    index=["task", "K", "seed", "scenario", "draw"],
    columns="method",
    values="l1",
).reset_index()

merged_e3 = piv_e3.merge(pi_df_all, on=["task", "K", "seed", "scenario", "draw"], how="inner")
assert len(merged_e3) == len(pi_df_all), "E3 merge length mismatch"

merged_e3["m"] = merged_e3["pi_true"].apply(np.max)

C_dict = {t: features[t]["C"] for t in TASKS}


def assign_bin(row):
    C = C_dict[row["task"]]
    edges = np.linspace(1.0 / C, 1.0, 6)
    idx = np.digitize(row["m"], edges) - 1
    return int(np.clip(idx, 0, 4))


merged_e3["bin_idx"] = merged_e3.apply(assign_bin, axis=1)
merged_e3["bin"] = merged_e3["bin_idx"] + 1
merged_e3["diff_A3_P5"] = merged_e3["A3"] - merged_e3["P5"]
merged_e3["diff_A3_T1"] = merged_e3["A3"] - merged_e3["T1"]

e3_per_task = (
    merged_e3.groupby(["task", "K", "scenario", "bin"])
    .agg(
        diff_A3_P5=("diff_A3_P5", "mean"),
        diff_A3_T1=("diff_A3_T1", "mean"),
        pool_count=("diff_A3_P5", "size"),
    )
    .reset_index()
)

e3_cross_records = []
for b in range(1, 6):
    sub = e3_per_task[e3_per_task.bin == b]
    if len(sub) == 0:
        continue
    task_means = sub.groupby("task")[["diff_A3_P5", "diff_A3_T1"]].mean()
    e3_cross_records.append(
        {
            "task": "average",
            "K": "all",
            "scenario": "all",
            "bin": b,
            "diff_A3_P5": float(task_means["diff_A3_P5"].mean()),
            "diff_A3_T1": float(task_means["diff_A3_T1"].mean()),
            "pool_count": int(sub["pool_count"].sum()),
        }
    )

e3_cross = pd.DataFrame(e3_cross_records)
e3_df = pd.concat([e3_per_task, e3_cross], ignore_index=True)
e3_df.to_csv(OUT / "e3_extremeness.csv", index=False)

# ----------------------------------------------------------------------------
# E4
# ----------------------------------------------------------------------------
ablation_methods = [
    "A3",
    "A3_d8",
    "A3_d16",
    "A3_d64",
    "A3_dino",
    "A3_clip",
    "A3_bmc",
    "A3_emp",
    "A3_diag",
    "A3_qda",
    "A3_pcaL",
    "CovEM",
]

a3_l1_cells = cell_mean("A3", "l1", CELLS, seedm_all)
a3_nll_cells = cell_mean("A3", "nll", CELLS, seedm_all)
a3_l1_mean = float(a3_l1_cells.mean())
a3_nll_mean = float(a3_nll_cells.mean())

e4_records = []
for m in ablation_methods:
    l1_cells = cell_mean(m, "l1", CELLS, seedm_all)
    nll_cells = cell_mean(m, "nll", CELLS, seedm_all)
    l1_mean = float(l1_cells.mean())
    nll_mean = float(nll_cells.mean())

    if m == "A3":
        l1_diff = 0.0
        nll_diff = 0.0
        wins_l1 = 0
        wins_nll = 0
        boot_point = 0.0
        boot_lo = 0.0
        boot_hi = 0.0
    else:
        l1_diff = l1_mean - a3_l1_mean
        nll_diff = nll_mean - a3_nll_mean
        wins_l1 = int((l1_cells < a3_l1_cells).sum())
        wins_nll = int((nll_cells < a3_nll_cells).sum())
        comp = compare_pair(m, "A3", "l1", CELLS)
        boot_point = comp["point"]
        boot_lo = comp["ci_lo"]
        boot_hi = comp["ci_hi"]

    rec = {
        "method": m,
        "mean_l1": l1_mean,
        "mean_nll": nll_mean,
        "l1_diff_vs_A3": l1_diff,
        "nll_diff_vs_A3": nll_diff,
        "wins_l1_vs_A3": wins_l1,
        "wins_nll_vs_A3": wins_nll,
        "boot_point_l1": boot_point,
        "boot_lo_l1": boot_lo,
        "boot_hi_l1": boot_hi,
    }
    for t in TASKS:
        cells_t = [(t, k, s) for k in KS for s in SCEN]
        rec[f"l1_{t}"] = float(cell_mean(m, "l1", cells_t, seedm_all).mean())
    e4_records.append(rec)

e4_df = pd.DataFrame(e4_records)
e4_df.to_csv(OUT / "e4_ablation.csv", index=False)

# ----------------------------------------------------------------------------
# E5
# ----------------------------------------------------------------------------
cal_seed = cal_raw.groupby(["task", "K", "posterior", "seed"])[["ece", "cw_ece", "nll", "acc"]].mean().reset_index()
cal_task = cal_seed.groupby(["task", "K", "posterior"])[["ece", "cw_ece", "nll", "acc"]].mean().reset_index()
cal_K = cal_task.groupby(["K", "posterior"])[["ece", "cw_ece", "nll", "acc"]].mean().reset_index()
cal_K["task"] = "average"

spearman_rows = []
for x_post, y_method in [("LogAvg", "P3"), ("BCTS_val", "P4")]:
    xs = []
    ys = []
    for K in [5, 10, 20]:
        for t in TASKS:
            xv = cal_task[
                (cal_task.task == t) & (cal_task.K == K) & (cal_task.posterior == x_post)
            ]["ece"].iloc[0]
            cells_tk = [(t, K, s) for s in SCEN]
            yv = float(cell_mean(y_method, "l1", cells_tk, seedm_new).mean())
            xs.append(float(xv))
            ys.append(yv)
    rho, p = spearmanr(xs, ys)
    spearman_rows.append(
        {
            "type": "spearman",
            "K": "5,10,20",
            "x": x_post,
            "y": y_method,
            "rho": float(rho),
            "p": float(p),
        }
    )

l1_vs_K_rows = []
for K in [5, 10, 20]:
    cells_k = [(t, K, s) for t in TASKS for s in SCEN]
    for m in ["P3", "P4", "P5", "A3"]:
        l1_mean = float(cell_mean(m, "l1", cells_k, seedm_new).mean())
        l1_vs_K_rows.append({"type": "l1_vs_K", "K": K, "method": m, "l1_mean": l1_mean})

e5_csv_records = []
for row in cal_task.itertuples():
    e5_csv_records.append(
        {
            "type": "cal_task",
            "task": row.task,
            "K": int(row.K),
            "posterior": row.posterior,
            "method": np.nan,
            "x": np.nan,
            "y": np.nan,
            "ece": float(row.ece),
            "cw_ece": float(row.cw_ece),
            "nll": float(row.nll),
            "acc": float(row.acc),
            "l1_mean": np.nan,
            "rho": np.nan,
            "p": np.nan,
        }
    )
for row in cal_K.itertuples():
    e5_csv_records.append(
        {
            "type": "cal_K",
            "task": row.task,
            "K": int(row.K),
            "posterior": row.posterior,
            "method": np.nan,
            "x": np.nan,
            "y": np.nan,
            "ece": float(row.ece),
            "cw_ece": float(row.cw_ece),
            "nll": float(row.nll),
            "acc": float(row.acc),
            "l1_mean": np.nan,
            "rho": np.nan,
            "p": np.nan,
        }
    )
for row in spearman_rows:
    e5_csv_records.append(
        {
            "type": row["type"],
            "task": np.nan,
            "K": row["K"],
            "posterior": np.nan,
            "method": np.nan,
            "x": row["x"],
            "y": row["y"],
            "ece": np.nan,
            "cw_ece": np.nan,
            "nll": np.nan,
            "acc": np.nan,
            "l1_mean": np.nan,
            "rho": row["rho"],
            "p": row["p"],
        }
    )
for row in l1_vs_K_rows:
    e5_csv_records.append(
        {
            "type": row["type"],
            "task": np.nan,
            "K": int(row["K"]),
            "posterior": np.nan,
            "method": row["method"],
            "x": np.nan,
            "y": np.nan,
            "ece": np.nan,
            "cw_ece": np.nan,
            "nll": np.nan,
            "acc": np.nan,
            "l1_mean": row["l1_mean"],
            "rho": np.nan,
            "p": np.nan,
        }
    )

e5_csv = pd.DataFrame(e5_csv_records)
e5_csv.to_csv(OUT / "e5_calib.csv", index=False)

l1_vs_K_df = pd.DataFrame(l1_vs_K_rows)
l1_vs_K_df.to_csv(OUT / "e5_l1_vs_K.csv", index=False)

pd.DataFrame(spearman_rows).to_csv(OUT / "e5_spearman.csv", index=False)

# ----------------------------------------------------------------------------
# E6
# ----------------------------------------------------------------------------
e6_methods = ["P5cal+A3", "A3own", "T1own", "P5cal", "A3"]
e6_method_summary = []
for m in e6_methods:
    mean_acc = float(cell_mean(m, "acc", CELLS, seedm_all).mean())
    mean_bacc = float(cell_mean(m, "bacc", CELLS, seedm_all).mean())
    mean_nll = float(cell_mean(m, "nll", CELLS, seedm_all).mean())
    e6_method_summary.append(
        {
            "method": m,
            "mean_acc": mean_acc,
            "mean_bacc": mean_bacc,
            "mean_nll": mean_nll,
        }
    )

e6_comparisons = []
for a, b in [("P5cal+A3", "T1own"), ("A3own", "T1own"), ("P5cal+A3", "P5cal")]:
    for col in ["acc", "bacc", "nll"]:
        comp = compare_pair(a, b, col, CELLS)
        e6_comparisons.append(comp)

e6_csv_records = []
for row in e6_method_summary:
    e6_csv_records.append(
        {
            "type": "method",
            "method": row["method"],
            "comparison": np.nan,
            "metric": np.nan,
            "value": np.nan,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "wins": np.nan,
            "mean_acc": row["mean_acc"],
            "mean_bacc": row["mean_bacc"],
            "mean_nll": row["mean_nll"],
        }
    )
for row in e6_comparisons:
    e6_csv_records.append(
        {
            "type": "comparison",
            "method": f"{row['a']} vs {row['b']}",
            "comparison": f"{row['a']}-{row['b']}",
            "metric": row["metric"],
            "value": row["point"],
            "ci_lo": row["ci_lo"],
            "ci_hi": row["ci_hi"],
            "wins": row["wins"],
            "mean_acc": np.nan,
            "mean_bacc": np.nan,
            "mean_nll": np.nan,
        }
    )

e6_df = pd.DataFrame(e6_csv_records)
e6_df.to_csv(OUT / "e6_downstream.csv", index=False)

# ----------------------------------------------------------------------------
# JSON
# ----------------------------------------------------------------------------
result = {
    "checks": {
        "new_total_rows": int(len(new_raw)),
        "new_seed_counts": [
            {"task": row.task, "K": int(row.K), "seed": int(row.seed)}
            for row in new_seed_counts.itertuples()
        ],
        "max_check_maxdiff": max_check,
        "trainfreq_max_diff": max_trainfreq_diff,
    },
    "e1": e1_records,
    "e2": {
        "method_summary": [
            {
                "task": row.task,
                "K": int(row.K),
                "app_p": float(row.app_p),
                "method": row.method,
                "l1": float(row.l1),
                "nll": float(row.nll),
                "bacc": float(row.bacc),
            }
            for row in app_method.itertuples()
        ],
        "a3_p5_l1_diff": [
            {
                "task": row.task,
                "K": int(row.K),
                "app_p": float(row.app_p),
                "diff": float(row.diff),
            }
            for row in app_diff_summary.itertuples()
        ],
    },
    "e3": {
        "trainfreq_max_diff": max_trainfreq_diff,
        "per_task": e3_per_task.to_dict(orient="records"),
        "cross_task": e3_cross.to_dict(orient="records"),
    },
    "e4": e4_records,
    "e5": {
        "cal_task": cal_task.to_dict(orient="records"),
        "cal_K": cal_K.to_dict(orient="records"),
        "spearman": spearman_rows,
        "l1_vs_K": l1_vs_K_rows,
    },
    "e6": {
        "method_summary": e6_method_summary,
        "comparisons": e6_comparisons,
    },
}


def clean_value(x):
    if isinstance(x, dict):
        return {k: clean_value(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean_value(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


with open(OUT / "e_analysis.json", "w", encoding="utf-8") as f:
    json.dump(clean_value(result), f, ensure_ascii=False, indent=2)

# ----------------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------------


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return ""
        return f"{float(x):.4f}"
    if isinstance(x, (int, np.integer)):
        return f"{int(x)}"
    return str(x)


md = []
md.append("# Follow-Up Experiments E1-E6 Analysis")
md.append("")
md.append("## Consistency Checks")
md.append(f"- Total followup rows: {len(new_raw)}")
md.append(f"- Max check_maxdiff (K=5,10): {max_check:.2e}")
md.append(f"- E3 TrainFreq reconstruction max diff: {max_trainfreq_diff:.2e}")
md.append("")
md.append("| task | K | seeds |")
md.append("|---|---:|---:|")
for row in new_seed_counts.itertuples():
    md.append(f"| {row.task} | {int(row.K)} | {int(row.seed)} |")

md.append("")
md.append("## E1 QuaPy Verification")
md.append("| pair | cells | self_l1 | quapy_l1 | diff | max_cell_abs | max_row_abs | quapy_nan |")
md.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
for row in e1_records:
    md.append(
        f"| {row['pair']} | {row['cells']} | {fmt(row['self_cell_l1'])} | "
        f"{fmt(row['quapy_cell_l1'])} | {fmt(row['diff'])} | "
        f"{fmt(row['max_cell_abs'])} | {fmt(row['max_row_abs'])} | {row['quapy_nan']} |"
    )

md.append("")
md.append("## E2 Binary Artificial Prevalence Protocol (APP)")
md.append("| task | K | app_p | method | l1 | nll | bacc |")
md.append("|---|---:|---:|---|---:|---:|---:|")
for row in e2_records:
    md.append(
        f"| {row['task']} | {row['K']} | {fmt(row['app_p'])} | {row['method']} | "
        f"{fmt(row['l1'])} | {fmt(row['nll'])} | {fmt(row['bacc'])} |"
    )

md.append("")
md.append("## E3 Prior Extremeness")
md.append("| task | K | scenario | bin | diff_A3_P5 | diff_A3_T1 | pool_count |")
md.append("|---|---|---|---:|---:|---:|---:|")
for row in e3_df.itertuples():
    md.append(
        f"| {row.task} | {row.K} | {row.scenario} | {int(row.bin)} | "
        f"{fmt(row.diff_A3_P5)} | {fmt(row.diff_A3_T1)} | {int(row.pool_count)} |"
    )

md.append("")
md.append("## E4 Ablation Study")
e4_task_cols = " | ".join([f"{t}_l1" for t in TASKS])
md.append(f"| method | mean_l1 | mean_nll | l1_diff | nll_diff | wins_l1 | wins_nll | boot_lo_l1 | boot_hi_l1 | {e4_task_cols} |")
md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|" + "---:|" * len(TASKS))
for row in e4_records:
    task_part = " | ".join([fmt(row[f"l1_{t}"]) for t in TASKS])
    md.append(
        f"| {row['method']} | {fmt(row['mean_l1'])} | {fmt(row['mean_nll'])} | "
        f"{fmt(row['l1_diff_vs_A3'])} | {fmt(row['nll_diff_vs_A3'])} | "
        f"{row['wins_l1_vs_A3']} | {row['wins_nll_vs_A3']} | "
        f"{fmt(row['boot_lo_l1'])} | {fmt(row['boot_hi_l1'])} | {task_part} |"
    )

md.append("")
md.append("## E5 Calibration and L1 vs K")
md.append("| type | task | K | posterior | method | x | y | ece | cw_ece | nll | acc | l1_mean | rho | p |")
md.append("|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
for row in e5_csv_records:
    md.append(
        f"| {row['type']} | {row['task'] if pd.notna(row['task']) else ''} | "
        f"{row['K']} | {row['posterior'] if pd.notna(row['posterior']) else ''} | "
        f"{row['method'] if pd.notna(row['method']) else ''} | "
        f"{row['x'] if pd.notna(row['x']) else ''} | {row['y'] if pd.notna(row['y']) else ''} | "
        f"{fmt(row['ece'])} | {fmt(row['cw_ece'])} | {fmt(row['nll'])} | {fmt(row['acc'])} | "
        f"{fmt(row['l1_mean'])} | {fmt(row['rho'])} | {fmt(row['p'])} |"
    )

md.append("")
md.append("## E6 Equal-Budget Downstream Comparison")
md.append("| type | method | comparison | metric | value | ci_lo | ci_hi | wins | mean_acc | mean_bacc | mean_nll |")
md.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
for row in e6_csv_records:
    md.append(
        f"| {row['type']} | {row['method']} | "
        f"{row['comparison'] if pd.notna(row['comparison']) else ''} | "
        f"{row['metric'] if pd.notna(row['metric']) else ''} | "
        f"{fmt(row['value'])} | {fmt(row['ci_lo'])} | {fmt(row['ci_hi'])} | "
        f"{row['wins'] if pd.notna(row['wins']) else ''} | "
        f"{fmt(row['mean_acc'])} | {fmt(row['mean_bacc'])} | {fmt(row['mean_nll'])} |"
    )

md_text = "\n".join(md)
with open(OUT / "e_analysis.md", "w", encoding="utf-8") as f:
    f.write(md_text)

print(md_text)
