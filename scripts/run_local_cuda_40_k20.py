"""Local CUDA 40-run/K=20 experiment runner.

This script is intentionally self-contained so it can run outside Colab.
It trains checkpoints via train.py subprocesses, evaluates validation/test
splits with extended collision metrics, selects one UNIV-tuned config per
loss, and writes report tables/figures.
"""

from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.distributions.multivariate_normal as torchdist
from torch.utils.data import DataLoader

from collision_aware_trajectory_prediction.metrics import collision_metrics, nodes_rel_to_nodes_abs, seq_to_nodes
from collision_aware_trajectory_prediction.model import social_stgcnn
from collision_aware_trajectory_prediction.paths import (
    CHECKPOINT_DIR,
    COMPLETE_FLAGS_DIR,
    DATASETS_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    MPLCONFIG_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    ensure_experiment_dirs,
)
from collision_aware_trajectory_prediction.utils import TrajectoryDataset

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))


SCENES_ALL = ["eth", "hotel", "univ", "zara1", "zara2"]
LOSS_NAMES = ["hinge", "exp", "inv", "gauss", "ecp", "analytic", "ttc", "social_mask"]
CORE_GRID = [(0.03, 0.2), (0.1, 0.2), (0.3, 0.2), (0.1, 0.3), (0.3, 0.3)]
K_MAIN = 20
SEED = 0
TRAIN_SCRIPT = Path(__file__).with_name("train.py")

TRAIN_DEFAULTS = {
    "obs_seq_len": 8,
    "pred_seq_len": 12,
    "batch_size": 128,
    "num_epochs": 250,
    "lr": 0.01,
    "lr_sh_rate": 150,
    "n_stgcnn": 1,
    "n_txpcnn": 5,
    "kernel_size": 3,
}


def result_path(*parts: str) -> str:
    return str(RESULTS_DIR.joinpath(*parts))


def ensure_dirs() -> None:
    ensure_experiment_dirs()


def sanitize(value) -> str:
    return str(value).replace(".", "p").replace("-", "m").replace("/", "_").replace(" ", "")


def nonempty(value) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    text = str(value)
    return text != "" and text.lower() != "nan"


def nanmean_or_nan(values):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0 or np.all(np.isnan(arr)):
        return np.nan
    return float(np.nanmean(arr))


def make_row(stage: str, scene: str, loss: str, lambda_col=0.0, d_min=0.2, seed=SEED, **kwargs):
    parts = [stage, scene, loss, f"lam{sanitize(lambda_col)}", f"d{sanitize(d_min)}"]
    for key in ["ecp_k", "analytic_beta", "ttc_threshold", "ttc_beta", "d_group", "mask_weight", "base_loss"]:
        if key in kwargs and nonempty(kwargs[key]):
            parts.append(f"{key}{sanitize(kwargs[key])}")
    parts.append(f"seed{seed}")
    tag = "-".join(parts)
    row = {
        "stage": stage,
        "scene": scene,
        "loss": loss,
        "lambda_col": float(lambda_col),
        "d_min": float(d_min),
        "seed": int(seed),
        "tag": tag,
        "config_id": "-".join(parts[2:-1]),
    }
    row.update(kwargs)
    return row


def build_stage_a(seed=SEED):
    return [make_row("localA", scene, "none", 0.0, 0.2, seed=seed) for scene in SCENES_ALL]


def build_stage_b(seed=SEED):
    rows = []
    for loss in LOSS_NAMES:
        for lambda_col, d_min in CORE_GRID:
            kwargs = {}
            if loss == "ecp":
                kwargs["ecp_k"] = 10
            elif loss == "analytic":
                kwargs["analytic_beta"] = 10
            elif loss == "ttc":
                kwargs["ttc_threshold"] = 2.0
                kwargs["ttc_beta"] = 5.0
            elif loss == "social_mask":
                kwargs["d_group"] = 0.5
                kwargs["mask_weight"] = 0.1
                kwargs["base_loss"] = "hinge"
            rows.append(make_row("localB", "univ", loss, lambda_col, d_min, seed=seed, **kwargs))
    return rows


def row_to_train_args(row, num_epochs=None):
    epochs = int(num_epochs if num_epochs is not None else TRAIN_DEFAULTS["num_epochs"])
    args = [
        str(TRAIN_SCRIPT),
        "--dataset", row["scene"],
        "--tag", row["tag"],
        "--collision_loss", row["loss"],
        "--lambda_col", str(row["lambda_col"]),
        "--d_min", str(row["d_min"]),
        "--seed", str(int(row.get("seed", SEED))),
        "--obs_seq_len", str(TRAIN_DEFAULTS["obs_seq_len"]),
        "--pred_seq_len", str(TRAIN_DEFAULTS["pred_seq_len"]),
        "--batch_size", str(TRAIN_DEFAULTS["batch_size"]),
        "--num_epochs", str(epochs),
        "--lr", str(TRAIN_DEFAULTS["lr"]),
        "--use_lrschd",
        "--lr_sh_rate", str(TRAIN_DEFAULTS["lr_sh_rate"]),
        "--n_stgcnn", str(TRAIN_DEFAULTS["n_stgcnn"]),
        "--n_txpcnn", str(TRAIN_DEFAULTS["n_txpcnn"]),
        "--kernel_size", str(TRAIN_DEFAULTS["kernel_size"]),
    ]
    if row["loss"] == "ecp" and nonempty(row.get("ecp_k")):
        args += ["--ecp_k", str(int(float(row["ecp_k"])))]
    if row["loss"] == "analytic" and nonempty(row.get("analytic_beta")):
        args += ["--analytic_beta", str(row["analytic_beta"])]
    if row["loss"] == "ttc":
        args += ["--ttc_threshold", str(row.get("ttc_threshold", 2.0)), "--ttc_beta", str(row.get("ttc_beta", 5.0))]
    if row["loss"] == "social_mask":
        args += [
            "--d_group", str(row.get("d_group", 0.5)),
            "--mask_weight", str(row.get("mask_weight", 0.1)),
            "--base_loss", str(row.get("base_loss", "hinge")),
        ]
    return args


def checkpoint_done(tag: str) -> bool:
    return (COMPLETE_FLAGS_DIR / f"{tag}.done").exists() and (CHECKPOINT_DIR / tag / "val_best.pth").exists()


def mark_done(tag: str) -> None:
    COMPLETE_FLAGS_DIR.mkdir(parents=True, exist_ok=True)
    (COMPLETE_FLAGS_DIR / f"{tag}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")


def write_manifest(rows, path: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def make_env(threads_per_run: int):
    env = os.environ.copy()
    repo = REPO_ROOT
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = str(threads_per_run)
    env["MKL_NUM_THREADS"] = str(threads_per_run)
    env["OPENBLAS_NUM_THREADS"] = str(threads_per_run)
    env["NUMEXPR_NUM_THREADS"] = str(threads_per_run)
    env["MPLCONFIGDIR"] = str(MPLCONFIG_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_manifest(rows, max_parallel: int, threads_per_run: int, num_epochs=None):
    ensure_dirs()
    env = make_env(threads_per_run)
    pending = [row for row in rows if not checkpoint_done(row["tag"])]
    print(f"[runner] total={len(rows)} pending={len(pending)} max_parallel={max_parallel} threads={threads_per_run}", flush=True)
    running = []
    last_status = time.time()

    def poll(block=False):
        nonlocal running, last_status
        while True:
            still = []
            for proc, row, out_handle, err_handle in running:
                ret = proc.poll()
                if ret is None:
                    still.append((proc, row, out_handle, err_handle))
                    continue
                out_handle.close()
                err_handle.close()
                tag = row["tag"]
                if ret == 0 and (CHECKPOINT_DIR / tag / "val_best.pth").exists():
                    mark_done(tag)
                    print(f"[done] {tag}", flush=True)
                else:
                    print(f"[failed ret={ret}] {tag}; see {LOGS_DIR / (tag + '.err.log')}", flush=True)
            running = still
            now = time.time()
            if running and now - last_status >= 60:
                active = ", ".join(row["tag"] for _, row, _, _ in running[:4])
                more = "" if len(running) <= 4 else f" ... +{len(running)-4} more"
                print(f"[heartbeat] running={len(running)} active={active}{more}", flush=True)
                last_status = now
            if not block or len(running) < max_parallel:
                break
            time.sleep(20)

    for row in pending:
        while len(running) >= max_parallel:
            poll(block=True)
        tag = row["tag"]
        print(f"[start] {tag}", flush=True)
        out = open(LOGS_DIR / f"{tag}.out.log", "w", buffering=1, encoding="utf-8", errors="replace")
        err = open(LOGS_DIR / f"{tag}.err.log", "w", buffering=1, encoding="utf-8", errors="replace")
        proc = subprocess.Popen(["python"] + row_to_train_args(row, num_epochs=num_epochs), stdout=out, stderr=err, env=env)
        running.append((proc, row, out, err))
        time.sleep(1)

    while running:
        poll(block=True)
    print("[runner] training complete", flush=True)


def as_scene_array(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    return arr


def build_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return social_stgcnn(
        n_stgcnn=args.n_stgcnn,
        n_txpcnn=args.n_txpcnn,
        output_feat=args.output_size,
        seq_len=args.obs_seq_len,
        kernel_size=args.kernel_size,
        pred_seq_len=args.pred_seq_len,
    ).to(device)


def evaluate_checkpoint_split(checkpoint_dir: str, split="test", ksteps=K_MAIN, d_col=0.2, dt=0.4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(checkpoint_dir)
    with open(checkpoint_dir / "args.pkl", "rb") as f:
        args = pickle.load(f)

    dset = TrajectoryDataset(
        str(DATASETS_DIR / args.dataset / split),
        obs_len=args.obs_seq_len,
        pred_len=args.pred_seq_len,
        skip=1,
        norm_lap_matr=True,
    )
    loader = DataLoader(dset, batch_size=1, shuffle=False, num_workers=0)
    model = build_model(args)
    model.load_state_dict(torch.load(checkpoint_dir / "val_best.pth", map_location=device))
    model.eval()

    ade_bigls, fde_bigls = [], []
    metric_values = defaultdict(list)
    gt_metric_values = defaultdict(list)
    min_dist_arr = []
    per_scene_rows = []

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            batch = [tensor.to(device) for tensor in batch]
            obs_traj, pred_traj_gt, obs_traj_rel, pred_traj_gt_rel, non_linear_ped, loss_mask, V_obs, A_obs, V_tr, A_tr = batch
            num_objs = obs_traj.shape[1]
            V_pred, _ = model(V_obs.permute(0, 3, 1, 2), A_obs.squeeze())
            V_pred = V_pred.permute(0, 2, 3, 1).squeeze()[:, :num_objs, :]
            V_tr = V_tr.squeeze()[:, :num_objs, :]

            sx = torch.exp(V_pred[:, :, 2])
            sy = torch.exp(V_pred[:, :, 3])
            corr = torch.tanh(V_pred[:, :, 4]).clamp(-0.99, 0.99)
            cov = torch.zeros(V_pred.shape[0], V_pred.shape[1], 2, 2, device=device)
            cov[:, :, 0, 0] = sx * sx
            cov[:, :, 1, 1] = sy * sy
            cov[:, :, 0, 1] = corr * sx * sy
            cov[:, :, 1, 0] = corr * sx * sy
            mvn = torchdist.MultivariateNormal(V_pred[:, :, :2], cov)

            V_x = as_scene_array(seq_to_nodes(obs_traj.data.cpu().numpy().copy()))
            start_pos_np = V_x[-1, :num_objs, :].copy()
            V_y_abs = nodes_rel_to_nodes_abs(V_tr.data.cpu().numpy().copy(), start_pos_np.copy())
            V_y_abs = as_scene_array(V_y_abs)[:, :num_objs, :]
            V_pred_np = V_pred.data.cpu().numpy().copy()

            ade_per_ped = {n: [] for n in range(num_objs)}
            fde_per_ped = {n: [] for n in range(num_objs)}
            samples = []
            for _ in range(ksteps):
                sampled_rel = mvn.sample()
                sampled_abs = nodes_rel_to_nodes_abs(sampled_rel.data.cpu().numpy().copy(), start_pos_np.copy())
                sampled_abs = as_scene_array(sampled_abs)[:, :num_objs, :]
                samples.append(sampled_abs)
                err = np.sqrt(((sampled_abs - V_y_abs) ** 2).sum(-1))
                for n in range(num_objs):
                    ade_per_ped[n].append(float(err[:, n].mean()))
                    fde_per_ped[n].append(float(err[-1, n]))

            for n in range(num_objs):
                ade_bigls.append(min(ade_per_ped[n]))
                fde_bigls.append(min(fde_per_ped[n]))

            col = collision_metrics(samples, V_y_abs, d_col=d_col, dt=dt, V_pred_np=V_pred_np, start_pos_np=start_pos_np)
            gt_col = collision_metrics([V_y_abs], V_y_abs, d_col=d_col, dt=dt)
            scene_row = {"SceneStep": step, "NumAgents": num_objs}
            for key, value in col.items():
                if key == "MinDist_arr":
                    min_dist_arr.extend(value)
                else:
                    metric_values[key].append(value)
                    scene_row[key] = value
            for key, value in gt_col.items():
                if key != "MinDist_arr":
                    gt_metric_values[f"GT_{key}"].append(value)
                    scene_row[f"GT_{key}"] = value
            per_scene_rows.append(scene_row)

    result = {
        "Run": checkpoint_dir.name,
        "Dataset": args.dataset,
        "Split": split,
        "K": ksteps,
        "ADE": float(np.mean(ade_bigls)) if ade_bigls else np.nan,
        "FDE": float(np.mean(fde_bigls)) if fde_bigls else np.nan,
    }
    for key, values in metric_values.items():
        result[key] = nanmean_or_nan(values)
    for key, values in gt_metric_values.items():
        result[key] = nanmean_or_nan(values)
    result["ExcessColRate"] = result.get("ColRate_avg", np.nan) - result.get("GT_ColRate_avg", np.nan)
    result["ExcessPenetration"] = result.get("MeanPenetration", np.nan) - result.get("GT_MeanPenetration", np.nan)
    result["MinDist_arr"] = min_dist_arr
    return result, per_scene_rows


def evaluate_many(checkpoint_dirs, output_csv: str, split="test", ksteps=K_MAIN, force=False):
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scene_csv = RESULTS_DIR / "per_scene" / f"{output_csv.stem}_per_scene.csv"
    checkpoint_dirs = [str(p) for p in checkpoint_dirs]
    expected = [str(Path(p).name) for p in checkpoint_dirs if (Path(p) / "val_best.pth").exists()]
    existing = pd.read_csv(output_csv) if output_csv.exists() and not force else pd.DataFrame()
    scene_existing = pd.read_csv(scene_csv) if scene_csv.exists() and not force else pd.DataFrame()
    if expected and "Run" in existing.columns:
        existing = existing[existing["Run"].astype(str).isin(expected)].copy()
    if expected and "Run" in scene_existing.columns:
        scene_existing = scene_existing[scene_existing["Run"].astype(str).isin(expected)].copy()
    done_runs = set(existing["Run"].astype(str)) if "Run" in existing.columns else set()
    missing = [p for p in checkpoint_dirs if (Path(p) / "val_best.pth").exists() and Path(p).name not in done_runs]

    if expected and not missing:
        print(f"[eval skip] {output_csv} already covers {len(expected)} runs", flush=True)
        return existing

    rows = [] if existing.empty else existing.to_dict("records")
    scene_rows = [] if scene_existing.empty else scene_existing.to_dict("records")
    for ckpt in missing:
        print(f"[eval] {ckpt} split={split} K={ksteps}", flush=True)
        result, per_scene = evaluate_checkpoint_split(ckpt, split=split, ksteps=ksteps)
        min_dist_arr = result.pop("MinDist_arr", [])
        rows.append(result)
        for srow in per_scene:
            srow.update({"Run": result["Run"], "Dataset": result["Dataset"], "Split": split, "K": ksteps})
            scene_rows.append(srow)
        np.save(output_csv.parent / f"{result['Run']}_{split}_k{ksteps}_mindist.npy", np.asarray(min_dist_arr, dtype=float))
        pd.DataFrame(rows).drop_duplicates(subset=["Run"], keep="last").to_csv(output_csv, index=False)
        pd.DataFrame(scene_rows).to_csv(scene_csv, index=False)

    df = pd.DataFrame(rows).drop_duplicates(subset=["Run"], keep="last")
    df.to_csv(output_csv, index=False)
    pd.DataFrame(scene_rows).to_csv(scene_csv, index=False)
    return df


def checkpoint_dirs(rows):
    return [str(CHECKPOINT_DIR / row["tag"]) for row in rows]


def add_baseline_ratios(result_csv, manifest_csv, baseline_csv, out_csv):
    res = pd.read_csv(result_csv)
    man = pd.read_csv(manifest_csv)
    base = pd.read_csv(baseline_csv)
    merged = res.merge(man, left_on="Run", right_on="tag", suffixes=("", "_cfg"))
    base_small = base[["Dataset", "ADE", "FDE", "ColRate_avg", "MeanPenetration"]].rename(
        columns={
            "ADE": "Base_ADE",
            "FDE": "Base_FDE",
            "ColRate_avg": "Base_ColRate_avg",
            "MeanPenetration": "Base_MeanPenetration",
        }
    )
    merged = merged.merge(base_small, on="Dataset")
    merged["ADE_ratio"] = merged["ADE"] / merged["Base_ADE"]
    merged["FDE_ratio"] = merged["FDE"] / merged["Base_FDE"]
    merged["ColRate_reduction_pct"] = 100.0 * (merged["Base_ColRate_avg"] - merged["ColRate_avg"]) / merged["Base_ColRate_avg"].replace(0, np.nan)
    merged["Penetration_reduction_pct"] = 100.0 * (merged["Base_MeanPenetration"] - merged["MeanPenetration"]) / merged["Base_MeanPenetration"].replace(0, np.nan)
    merged.to_csv(out_csv, index=False)
    return merged


def normalized_lower_better(series):
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    s = s.fillna(s.max(skipna=True))
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def select_one_config_per_loss(merged_csv, out_csv):
    merged = pd.read_csv(merged_csv)
    selected = []
    for loss in LOSS_NAMES:
        sub = merged[merged["loss"] == loss].copy()
        if sub.empty:
            continue
        cand = pd.DataFrame()
        threshold_used = None
        for threshold in [1.05, 1.10, float("inf")]:
            cand = sub[(sub["ADE_ratio"] <= threshold) & (sub["FDE_ratio"] <= threshold)].copy()
            if not cand.empty:
                threshold_used = threshold
                break
        cand["score_col"] = normalized_lower_better(cand.get("ColRate_avg", np.nan))
        cand["score_pen"] = normalized_lower_better(cand.get("MeanPenetration", np.nan))
        cand["score_excess"] = normalized_lower_better(cand.get("ExcessColRate", np.nan))
        cand["score_near"] = normalized_lower_better(cand.get("NearColRate", np.nan))
        cand["collision_composite_score"] = (
            0.45 * cand["score_col"]
            + 0.30 * cand["score_pen"]
            + 0.15 * cand["score_excess"]
            + 0.10 * cand["score_near"]
        )
        best = cand.sort_values(["collision_composite_score", "ADE_ratio", "FDE_ratio"], ascending=True).iloc[0].copy()
        best["selection_threshold"] = threshold_used
        best["accuracy_tradeoff"] = bool(threshold_used > 1.05)
        selected.append(best)
    selected_df = pd.DataFrame(selected)
    selected_df.to_csv(out_csv, index=False)
    return selected_df


def build_stage_d(selected_df):
    rows = []
    for _, row in selected_df.iterrows():
        for scene in SCENES_ALL:
            kwargs = {}
            for key in ["ecp_k", "analytic_beta", "ttc_threshold", "ttc_beta", "d_group", "mask_weight", "base_loss"]:
                if key in row and nonempty(row[key]):
                    kwargs[key] = row[key]
            rows.append(make_row("localD", scene, row["loss"], float(row["lambda_col"]), float(row["d_min"]), seed=int(row.get("seed", SEED)), **kwargs))
    return rows


def add_method_columns(metrics_csv, manifest_csv, out_csv):
    df = pd.read_csv(metrics_csv)
    man = pd.read_csv(manifest_csv)
    meta_cols = [c for c in ["tag", "stage", "scene", "loss", "config_id", "lambda_col", "d_min"] if c in man.columns]
    df = df.merge(man[meta_cols].drop_duplicates("tag"), left_on="Run", right_on="tag", how="left")
    df["Method"] = df["loss"].fillna("unknown")
    df.loc[df["Method"] == "none", "Method"] = "baseline"
    df.to_csv(out_csv, index=False)
    return df


def write_report(final_k20, stage_a_rows, stage_d_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    manifest_all = pd.concat([pd.DataFrame(stage_a_rows), pd.DataFrame(stage_d_rows)], ignore_index=True)
    manifest_all.to_csv(result_path("final_manifest_all_k20.csv"), index=False)
    final = add_method_columns(result_path("stageD_final_test_k20.csv"), result_path("final_manifest_all_k20.csv"), result_path("stageD_final_test_k20_with_methods.csv"))
    summary = (
        final.groupby("Method")
        .agg(
            ADE=("ADE", "mean"),
            FDE=("FDE", "mean"),
            ColRate_avg=("ColRate_avg", "mean"),
            MeanPenetration=("MeanPenetration", "mean"),
            ExcessColRate=("ExcessColRate", "mean"),
            MinDist_p10=("MinDist_p10", "mean"),
        )
        .reset_index()
        .sort_values(["ADE", "ColRate_avg"])
    )
    summary.to_csv(result_path("report_method_summary_k20.csv"), index=False)

    base = final[final["Method"] == "baseline"][
        ["Dataset", "ADE", "FDE", "ColRate_avg", "MeanPenetration", "ExcessColRate", "MinDist_p10"]
    ].rename(
        columns={
            "ADE": "Baseline_ADE",
            "FDE": "Baseline_FDE",
            "ColRate_avg": "Baseline_ColRate_avg",
            "MeanPenetration": "Baseline_MeanPenetration",
            "ExcessColRate": "Baseline_ExcessColRate",
            "MinDist_p10": "Baseline_MinDist_p10",
        }
    )
    vs_base = final.merge(base, on="Dataset", how="left")
    for metric in ["ADE", "FDE", "ColRate_avg", "MeanPenetration", "ExcessColRate"]:
        denom = vs_base[f"Baseline_{metric}"].replace(0, np.nan)
        vs_base[f"{metric}_ratio_vs_baseline"] = vs_base[metric] / denom
        vs_base[f"{metric}_reduction_pct_vs_baseline"] = 100.0 * (vs_base[f"Baseline_{metric}"] - vs_base[metric]) / denom
    denom = vs_base["Baseline_MinDist_p10"].replace(0, np.nan)
    vs_base["MinDist_p10_ratio_vs_baseline"] = vs_base["MinDist_p10"] / denom
    vs_base["MinDist_p10_improvement_pct_vs_baseline"] = 100.0 * (vs_base["MinDist_p10"] - vs_base["Baseline_MinDist_p10"]) / denom
    vs_base.to_csv(result_path("stageD_final_vs_baseline_k20.csv"), index=False)

    comparison = (
        vs_base.groupby("Method")
        .agg(
            ADE_ratio=("ADE_ratio_vs_baseline", "mean"),
            FDE_ratio=("FDE_ratio_vs_baseline", "mean"),
            ColRate_reduction_pct=("ColRate_avg_reduction_pct_vs_baseline", "mean"),
            Penetration_reduction_pct=("MeanPenetration_reduction_pct_vs_baseline", "mean"),
            ExcessColRate_reduction_pct=("ExcessColRate_reduction_pct_vs_baseline", "mean"),
            MinDist_p10_improvement_pct=("MinDist_p10_improvement_pct_vs_baseline", "mean"),
        )
        .reset_index()
        .sort_values(["ADE_ratio", "FDE_ratio", "ColRate_reduction_pct"], ascending=[True, True, False])
    )
    comparison.to_csv(result_path("report_vs_baseline_summary_k20.csv"), index=False)

    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=final, x="ADE", y="MeanPenetration", hue="Method", style="Dataset", s=110)
    plt.title("ADE vs Mean Penetration, K=20")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ade_vs_mean_penetration_k20.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.barplot(data=final, x="Dataset", y="ColRate_avg", hue="Method")
    plt.title("Collision Rate By Dataset, K=20")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "colrate_by_dataset_k20.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.barplot(data=final, x="Dataset", y="MinDist_p10", hue="Method")
    plt.title("Minimum Distance p10 By Dataset, K=20")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mindist_p10_by_dataset_k20.png", dpi=160)
    plt.close()

    report = [
        "# Local CUDA 40-run K20 Summary",
        "All models use the same paper-aligned Social-STGCNN training configuration.",
        "Hyperparameters are tuned only on UNIV validation. Final selected configs are evaluated on all five test scenes.",
        "This local run evaluates K=20 only; K=100 is left as a future robustness check.",
        summary.to_markdown(index=False),
        "## Relative To Same-Run Baseline",
        comparison.to_markdown(index=False),
    ]
    (RESULTS_DIR / "report_summary.md").write_text("\n\n".join(report), encoding="utf-8")
    return summary


def check_cuda():
    print(f"[env] torch={torch.__version__}")
    print(f"[env] cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Install CUDA PyTorch or use the CPU runner.")
    print(f"[env] device={torch.cuda.get_device_name(0)}")


def run_smoke(args):
    check_cuda()
    smoke_row = make_row("localSmoke", "univ", "none", 0.0, 0.2, seed=args.seed)
    run_manifest([smoke_row], max_parallel=1, threads_per_run=args.threads_per_run, num_epochs=2)
    smoke_df = evaluate_many(checkpoint_dirs([smoke_row]), result_path("local_cuda_smoke_val_k2.csv"), split="val", ksteps=2)
    required = {"Run", "Dataset", "ADE", "FDE", "ColRate_avg", "MeanPenetration", "ExcessColRate"}
    missing = required - set(smoke_df.columns)
    if missing:
        raise RuntimeError(f"Smoke eval missing columns: {sorted(missing)}")
    print(smoke_df[["Run", "Dataset", "ADE", "FDE", "ColRate_avg", "MeanPenetration", "ExcessColRate"]])


def run_all(args):
    check_cuda()
    ensure_dirs()
    stage_a = build_stage_a(seed=args.seed)
    stage_b = build_stage_b(seed=args.seed)
    write_manifest(stage_a, result_path("stageA_manifest_local_cuda.csv"))
    write_manifest(stage_b, result_path("stageB_univ40_manifest.csv"))

    print("[stageA] train baselines")
    run_manifest(stage_a, max_parallel=args.max_parallel, threads_per_run=args.threads_per_run)
    stage_a_ckpts = checkpoint_dirs(stage_a)
    evaluate_many(stage_a_ckpts, result_path("stageA_baseline_val_k20.csv"), split="val", ksteps=K_MAIN)
    evaluate_many(stage_a_ckpts, result_path("stageA_baseline_test_k20.csv"), split="test", ksteps=K_MAIN)

    print("[stageB] train UNIV compact tuning grid")
    run_manifest(stage_b, max_parallel=args.max_parallel, threads_per_run=args.threads_per_run)
    evaluate_many(checkpoint_dirs(stage_b), result_path("stageB_univ40_val_k20.csv"), split="val", ksteps=K_MAIN)

    print("[stageC] select one config per loss")
    add_baseline_ratios(
        result_path("stageB_univ40_val_k20.csv"),
        result_path("stageB_univ40_manifest.csv"),
        result_path("stageA_baseline_val_k20.csv"),
        result_path("stageB_univ40_val_with_baseline_ratios.csv"),
    )
    selected = select_one_config_per_loss(
        result_path("stageB_univ40_val_with_baseline_ratios.csv"),
        result_path("stageC_selected_one_per_loss_40run.csv"),
    )
    print(selected[["loss", "tag", "lambda_col", "d_min", "ADE_ratio", "FDE_ratio", "collision_composite_score", "accuracy_tradeoff"]])

    print("[stageD] final five-scene training")
    stage_d = build_stage_d(selected)
    write_manifest(stage_d, result_path("stageD_manifest.csv"))
    run_manifest(stage_d, max_parallel=args.max_parallel, threads_per_run=args.threads_per_run)

    print("[eval] final K=20 test")
    evaluate_many(checkpoint_dirs(stage_a) + checkpoint_dirs(stage_d), result_path("stageD_final_test_k20.csv"), split="test", ksteps=K_MAIN)

    print("[report] write summary and figures")
    summary = write_report(result_path("stageD_final_test_k20.csv"), stage_a, stage_d)
    print(summary)


def parse_args():
    parser = argparse.ArgumentParser(description="Run local CUDA 40-run/K20 collision-aware experiments.")
    parser.add_argument("--max_parallel", type=int, default=3)
    parser.add_argument("--threads_per_run", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke-only", action="store_true", help="Only run the 2-epoch CUDA smoke test.")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dirs()
    if args.smoke_only:
        run_smoke(args)
    else:
        run_smoke(args)
        run_all(args)


if __name__ == "__main__":
    main()
