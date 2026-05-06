"""Dataset-wise local CUDA tuning runner for K=20.

This runner keeps train.py unchanged. It performs 40-epoch proxy tuning for
each loss/dataset pair, confirms only the strongest new candidates with full
250-epoch training, and falls back to the existing Stage D incumbents.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_local_cuda_40_k20 import (
    K_MAIN,
    LOSS_NAMES,
    SCENES_ALL,
    SEED,
    check_cuda,
    checkpoint_dirs,
    ensure_dirs,
    evaluate_many,
    make_row,
    nonempty,
    REPO_ROOT,
    result_path,
    run_manifest,
    write_manifest,
)


SHORT_STAGE = "dwS"
FULL_STAGE = "dwF"
SMOKE_STAGE = "dwSmoke"

LOSS_CANDIDATES = {
    "hinge": [
        {"role": "incumbent", "lambda_col": 0.30, "d_min": 0.2},
        {"role": "candidate_a", "lambda_col": 0.10, "d_min": 0.2},
        {"role": "candidate_b", "lambda_col": 0.30, "d_min": 0.3},
    ],
    "exp": [
        {"role": "incumbent", "lambda_col": 0.30, "d_min": 0.2},
        {"role": "candidate_a", "lambda_col": 0.10, "d_min": 0.2},
        {"role": "candidate_b", "lambda_col": 0.30, "d_min": 0.3},
    ],
    "inv": [
        {"role": "incumbent", "lambda_col": 0.30, "d_min": 0.2},
        {"role": "candidate_a", "lambda_col": 0.10, "d_min": 0.2},
        {"role": "candidate_b", "lambda_col": 0.30, "d_min": 0.3},
    ],
    "gauss": [
        {"role": "incumbent", "lambda_col": 0.10, "d_min": 0.3},
        {"role": "candidate_a", "lambda_col": 0.10, "d_min": 0.2},
        {"role": "candidate_b", "lambda_col": 0.30, "d_min": 0.3},
    ],
    "ecp": [
        {"role": "incumbent", "lambda_col": 0.10, "d_min": 0.2, "ecp_k": 10},
        {"role": "candidate_a", "lambda_col": 0.03, "d_min": 0.2, "ecp_k": 10},
        {"role": "candidate_b", "lambda_col": 0.10, "d_min": 0.3, "ecp_k": 10},
    ],
    "analytic": [
        {"role": "incumbent", "lambda_col": 0.03, "d_min": 0.2, "analytic_beta": 10},
        {"role": "candidate_a", "lambda_col": 0.10, "d_min": 0.2, "analytic_beta": 10},
        {"role": "candidate_b", "lambda_col": 0.03, "d_min": 0.3, "analytic_beta": 10},
    ],
    "ttc": [
        {"role": "incumbent", "lambda_col": 0.03, "d_min": 0.2, "ttc_threshold": 2.0, "ttc_beta": 5.0},
        {"role": "candidate_a", "lambda_col": 0.03, "d_min": 0.2, "ttc_threshold": 1.0, "ttc_beta": 5.0},
        {"role": "candidate_b", "lambda_col": 0.10, "d_min": 0.2, "ttc_threshold": 1.0, "ttc_beta": 5.0},
    ],
    "social_mask": [
        {
            "role": "incumbent",
            "lambda_col": 0.10,
            "d_min": 0.2,
            "d_group": 0.5,
            "mask_weight": 0.1,
            "base_loss": "hinge",
        },
        {
            "role": "candidate_a",
            "lambda_col": 0.03,
            "d_min": 0.2,
            "d_group": 0.5,
            "mask_weight": 0.1,
            "base_loss": "hinge",
        },
        {
            "role": "candidate_b",
            "lambda_col": 0.10,
            "d_min": 0.3,
            "d_group": 0.5,
            "mask_weight": 0.1,
            "base_loss": "hinge",
        },
    ],
}

OPTIONAL_KEYS = ["ecp_k", "analytic_beta", "ttc_threshold", "ttc_beta", "d_group", "mask_weight", "base_loss"]
COLLISION_WEIGHTS = {
    "ColRate_avg": 0.45,
    "MeanPenetration": 0.30,
    "ExcessColRate": 0.15,
    "NearColRate": 0.10,
}


def candidate_kwargs(candidate):
    return {key: candidate[key] for key in OPTIONAL_KEYS if key in candidate and nonempty(candidate[key])}


def make_candidate_row(stage, scene, loss, candidate, seed=SEED):
    row = make_row(
        stage,
        scene,
        loss,
        lambda_col=candidate["lambda_col"],
        d_min=candidate["d_min"],
        seed=seed,
        **candidate_kwargs(candidate),
    )
    row["candidate_role"] = candidate["role"]
    row["candidate_label"] = candidate["role"]
    row["selected_source"] = "short_proxy"
    return row


def build_short_rows(seed=SEED):
    rows = []
    for scene in SCENES_ALL:
        for loss in LOSS_NAMES:
            for candidate in LOSS_CANDIDATES[loss]:
                rows.append(make_candidate_row(SHORT_STAGE, scene, loss, candidate, seed=seed))
    return rows


def make_full_confirm_row(short_row):
    candidate = {
        "role": short_row.get("candidate_role", "confirmed_new"),
        "lambda_col": float(short_row["lambda_col"]),
        "d_min": float(short_row["d_min"]),
    }
    for key in OPTIONAL_KEYS:
        if key in short_row and nonempty(short_row[key]):
            candidate[key] = short_row[key]
    row = make_candidate_row(FULL_STAGE, short_row["scene"], short_row["loss"], candidate, seed=int(short_row.get("seed", SEED)))
    row["candidate_role"] = short_row.get("candidate_role", "confirmed_new")
    row["candidate_label"] = short_row.get("candidate_label", row["candidate_role"])
    row["selected_source"] = "confirmed_new"
    return row


def load_manifest(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Required manifest missing: {path}")
    return pd.read_csv(p)


def records_from_manifest(path):
    return load_manifest(path).to_dict("records")


def collision_composite(df):
    score = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    for column, weight in COLLISION_WEIGHTS.items():
        values = pd.to_numeric(df.get(column, 0.0), errors="coerce").fillna(0.0)
        score += weight * values
    return score


def merge_metrics_manifest(metrics_csv, manifest_csv):
    metrics = pd.read_csv(metrics_csv)
    manifest = pd.read_csv(manifest_csv)
    meta_cols = [c for c in manifest.columns if c != "Run"]
    return metrics.merge(manifest[meta_cols].drop_duplicates("tag"), left_on="Run", right_on="tag", how="left")


def try_merge_metrics_manifest(metrics_csv, manifest_csv):
    try:
        if not Path(metrics_csv).exists() or not Path(manifest_csv).exists():
            return pd.DataFrame()
        if Path(metrics_csv).stat().st_size == 0 or Path(manifest_csv).stat().st_size == 0:
            return pd.DataFrame()
        return merge_metrics_manifest(metrics_csv, manifest_csv)
    except (pd.errors.EmptyDataError, KeyError):
        return pd.DataFrame()


def select_short_winners(short_val_csv, short_manifest_csv, out_csv):
    merged = merge_metrics_manifest(short_val_csv, short_manifest_csv)
    merged["collision_composite"] = collision_composite(merged)
    selected = []
    for (scene, loss), group in merged.groupby(["scene", "loss"], dropna=False):
        incumbent_rows = group[group["candidate_role"] == "incumbent"]
        if incumbent_rows.empty:
            incumbent = group.sort_values("collision_composite").iloc[0]
        else:
            incumbent = incumbent_rows.iloc[0]

        group = group.copy()
        group["ADE_ratio_to_short_incumbent"] = group["ADE"] / max(float(incumbent["ADE"]), 1e-12)
        group["FDE_ratio_to_short_incumbent"] = group["FDE"] / max(float(incumbent["FDE"]), 1e-12)
        eligible = group[(group["ADE_ratio_to_short_incumbent"] <= 1.05) & (group["FDE_ratio_to_short_incumbent"] <= 1.05)]
        if eligible.empty:
            best = incumbent.copy()
            selection_reason = "fallback_incumbent_no_short_eligible"
        else:
            best = eligible.sort_values(["collision_composite", "ADE_ratio_to_short_incumbent", "FDE_ratio_to_short_incumbent"]).iloc[0].copy()
            selection_reason = "short_collision_best"

        inc_score = float(incumbent["collision_composite"])
        best_score = float(best["collision_composite"])
        denom = abs(inc_score) if abs(inc_score) > 1e-12 else np.nan
        best["short_incumbent_tag"] = incumbent["tag"]
        best["short_incumbent_ADE"] = incumbent["ADE"]
        best["short_incumbent_FDE"] = incumbent["FDE"]
        best["short_incumbent_collision_composite"] = inc_score
        best["short_collision_composite_reduction_pct"] = 100.0 * (inc_score - best_score) / denom
        best["selection_reason"] = selection_reason
        selected.append(best)

    selected_df = pd.DataFrame(selected).sort_values(["scene", "loss"])
    selected_df.to_csv(out_csv, index=False)
    return selected_df


def choose_full_confirm_rows(short_selection_df, limit):
    candidates = short_selection_df[short_selection_df["candidate_role"] != "incumbent"].copy()
    if candidates.empty:
        return []
    candidates["confirm_rank_score"] = pd.to_numeric(
        candidates["short_collision_composite_reduction_pct"], errors="coerce"
    ).fillna(-np.inf)
    candidates = candidates.sort_values(
        ["confirm_rank_score", "ADE_ratio_to_short_incumbent", "FDE_ratio_to_short_incumbent"],
        ascending=[False, True, True],
    ).head(int(limit))
    rows = []
    for _, row in candidates.iterrows():
        rows.append(make_full_confirm_row(row.to_dict()))
    return rows


def seed_eval_csv(output_csv, expected_runs, source_csvs):
    output = Path(output_csv)
    if output.exists():
        return
    rows = []
    expected = set(expected_runs)
    for source in source_csvs:
        p = Path(source)
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if "Run" not in df.columns:
            continue
        rows.append(df[df["Run"].astype(str).isin(expected)].copy())
    if rows:
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(rows, ignore_index=True).drop_duplicates("Run", keep="last").to_csv(output, index=False)


def config_string(row):
    pieces = [f"lambda={float(row['lambda_col']):.2f}", f"d_min={float(row['d_min']):.1f}"]
    for key in OPTIONAL_KEYS:
        if key in row and nonempty(row[key]):
            pieces.append(f"{key}={row[key]}")
    return ", ".join(pieces)


def prepare_full_candidate_pool(incumbent_val_csv, incumbent_manifest_csv, full_val_csv, full_manifest_csv, baseline_val_csv):
    incumbent = merge_metrics_manifest(incumbent_val_csv, incumbent_manifest_csv)
    incumbent["selected_source"] = "incumbent"
    confirmed = try_merge_metrics_manifest(full_val_csv, full_manifest_csv)
    if not confirmed.empty:
        confirmed["selected_source"] = "confirmed_new"

    pool = pd.concat([incumbent, confirmed], ignore_index=True, sort=False)
    pool["collision_composite"] = collision_composite(pool)
    baseline = pd.read_csv(baseline_val_csv)[["Dataset", "ADE", "FDE"]].rename(
        columns={"ADE": "baseline_val_ADE", "FDE": "baseline_val_FDE"}
    )
    pool = pool.merge(baseline, on="Dataset", how="left")
    pool["ADE_ratio_vs_baseline_val"] = pool["ADE"] / pool["baseline_val_ADE"].replace(0, np.nan)
    pool["FDE_ratio_vs_baseline_val"] = pool["FDE"] / pool["baseline_val_FDE"].replace(0, np.nan)
    pool["config_string"] = pool.apply(config_string, axis=1)
    return pool


def select_final_models(pool, out_csv):
    selected = []
    for (scene, loss), group in pool.groupby(["scene", "loss"], dropna=False):
        group = group.copy()
        incumbent = group[group["selected_source"] == "incumbent"]
        eligible = group[(group["ADE_ratio_vs_baseline_val"] <= 1.05) & (group["FDE_ratio_vs_baseline_val"] <= 1.05)]
        if not eligible.empty:
            best = eligible.sort_values(["collision_composite", "ADE_ratio_vs_baseline_val", "FDE_ratio_vs_baseline_val"]).iloc[0].copy()
            best["accuracy_tradeoff"] = False
            best["final_selection_reason"] = "best_collision_under_baseline_1p05"
        elif not incumbent.empty:
            best = incumbent.iloc[0].copy()
            best["accuracy_tradeoff"] = True
            best["final_selection_reason"] = "fallback_incumbent_no_val_eligible"
        else:
            best = group.sort_values(["ADE_ratio_vs_baseline_val", "FDE_ratio_vs_baseline_val"]).iloc[0].copy()
            best["accuracy_tradeoff"] = True
            best["final_selection_reason"] = "fallback_best_accuracy_no_incumbent"
        best["selected_tag"] = best["Run"]
        selected.append(best)

    selected_df = pd.DataFrame(selected).sort_values(["scene", "loss"])
    selected_df.to_csv(out_csv, index=False)
    return selected_df


def rows_by_tag(*manifests):
    result = {}
    for manifest in manifests:
        for row in manifest:
            result[str(row["tag"])] = row
    return result


def build_final_manifest(selected_df, baseline_rows, incumbent_rows, full_rows):
    lookup = rows_by_tag(baseline_rows, incumbent_rows, full_rows)
    rows = []
    for row in baseline_rows:
        copy = dict(row)
        copy["selected_source"] = "baseline"
        copy["final_loss"] = "baseline"
        rows.append(copy)
    for _, selected in selected_df.iterrows():
        tag = str(selected["selected_tag"])
        if tag not in lookup:
            continue
        copy = dict(lookup[tag])
        copy["selected_source"] = selected.get("selected_source", "unknown")
        copy["final_loss"] = selected.get("loss", copy.get("loss", "unknown"))
        copy["accuracy_tradeoff"] = bool(selected.get("accuracy_tradeoff", False))
        rows.append(copy)
    return rows


def add_final_metadata(final_test_csv, final_manifest_csv):
    metrics = pd.read_csv(final_test_csv)
    manifest = pd.read_csv(final_manifest_csv)
    meta_cols = [c for c in manifest.columns if c != "Run"]
    merged = metrics.merge(manifest[meta_cols].drop_duplicates("tag"), left_on="Run", right_on="tag", how="left")
    merged["Method"] = merged["loss"].fillna("unknown")
    merged.loc[merged["loss"] == "none", "Method"] = "baseline"
    return merged


def write_comparison_outputs(final_test_csv, final_manifest_csv, selected_csv):
    final = add_final_metadata(final_test_csv, final_manifest_csv)
    final.to_csv(result_path("datasetwise_final_test_with_methods_k20.csv"), index=False)
    selected = pd.read_csv(selected_csv)

    baseline = final[final["Method"] == "baseline"][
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

    loss_rows = final[final["Method"] != "baseline"].copy()
    comp = loss_rows.merge(baseline, on="Dataset", how="left")
    for metric in ["ADE", "FDE", "ColRate_avg", "MeanPenetration", "ExcessColRate"]:
        denom = comp[f"Baseline_{metric}"].replace(0, np.nan)
        comp[f"{metric}_ratio_vs_baseline"] = comp[metric] / denom
        comp[f"{metric}_reduction_pct_vs_baseline"] = 100.0 * (comp[f"Baseline_{metric}"] - comp[metric]) / denom
    denom = comp["Baseline_MinDist_p10"].replace(0, np.nan)
    comp["MinDist_p10_improvement_pct_vs_baseline"] = 100.0 * (comp["MinDist_p10"] - comp["Baseline_MinDist_p10"]) / denom

    selected_small = selected[
        [
            "selected_tag",
            "scene",
            "loss",
            "selected_source",
            "config_string",
            "accuracy_tradeoff",
            "final_selection_reason",
        ]
    ].rename(columns={"selected_tag": "Run", "config_string": "Datasetwise_config", "scene": "Dataset_cfg", "loss": "Loss_cfg"})
    comp = comp.merge(selected_small, on="Run", how="left")
    if "selected_source_y" in comp.columns:
        comp["selected_source"] = comp["selected_source_y"].combine_first(comp.get("selected_source_x"))
    if "accuracy_tradeoff_y" in comp.columns:
        comp["accuracy_tradeoff"] = comp["accuracy_tradeoff_y"].combine_first(comp.get("accuracy_tradeoff_x"))

    incumbent_manifest = pd.read_csv(result_path("stageD_manifest.csv"))
    global_cfg = incumbent_manifest[["scene", "loss", "config_id"]].rename(
        columns={"scene": "Dataset", "loss": "Method", "config_id": "Global_config"}
    )
    comp = comp.merge(global_cfg, on=["Dataset", "Method"], how="left")
    comp_out = comp[
        [
            "Dataset",
            "Method",
            "Global_config",
            "Datasetwise_config",
            "selected_source",
            "accuracy_tradeoff",
            "ADE",
            "FDE",
            "ADE_ratio_vs_baseline",
            "FDE_ratio_vs_baseline",
            "ColRate_avg",
            "MeanPenetration",
            "MinDist_p10",
            "ColRate_avg_reduction_pct_vs_baseline",
            "MeanPenetration_reduction_pct_vs_baseline",
            "MinDist_p10_improvement_pct_vs_baseline",
            "final_selection_reason",
        ]
    ].sort_values(["Dataset", "Method"])
    comp_out.to_csv(result_path("datasetwise_model_comparison_k20.csv"), index=False)

    global_test = pd.read_csv(result_path("stageD_final_test_k20_with_methods.csv"))
    global_loss = global_test[global_test["Method"] != "baseline"][
        ["Dataset", "Method", "ADE", "FDE", "ColRate_avg", "MeanPenetration", "MinDist_p10"]
    ].rename(
        columns={
            "ADE": "Global_ADE",
            "FDE": "Global_FDE",
            "ColRate_avg": "Global_ColRate_avg",
            "MeanPenetration": "Global_MeanPenetration",
            "MinDist_p10": "Global_MinDist_p10",
        }
    )
    vs_global = comp_out.merge(global_loss, on=["Dataset", "Method"], how="left")
    vs_global["ADE_delta_vs_global"] = vs_global["ADE"] - vs_global["Global_ADE"]
    vs_global["FDE_delta_vs_global"] = vs_global["FDE"] - vs_global["Global_FDE"]
    vs_global["ColRate_delta_vs_global"] = vs_global["ColRate_avg"] - vs_global["Global_ColRate_avg"]
    vs_global["MeanPenetration_delta_vs_global"] = vs_global["MeanPenetration"] - vs_global["Global_MeanPenetration"]
    vs_global["MinDist_p10_delta_vs_global"] = vs_global["MinDist_p10"] - vs_global["Global_MinDist_p10"]
    vs_global.to_csv(result_path("datasetwise_vs_global_selection_k20.csv"), index=False)

    method_summary = (
        comp_out.groupby("Method")
        .agg(
            ADE_ratio=("ADE_ratio_vs_baseline", "mean"),
            FDE_ratio=("FDE_ratio_vs_baseline", "mean"),
            ColRate_reduction_pct=("ColRate_avg_reduction_pct_vs_baseline", "mean"),
            Penetration_reduction_pct=("MeanPenetration_reduction_pct_vs_baseline", "mean"),
            MinDist_p10_improvement_pct=("MinDist_p10_improvement_pct_vs_baseline", "mean"),
        )
        .reset_index()
        .sort_values(["ColRate_reduction_pct", "Penetration_reduction_pct"], ascending=[False, False])
    )
    method_summary.to_csv(result_path("datasetwise_method_summary_k20.csv"), index=False)
    write_markdown_report(comp_out, method_summary)
    return comp_out


def write_markdown_report(comp_out, method_summary):
    lines = [
        "# Dataset-wise Model Comparison K20",
        "",
        "This report uses only full 250-epoch checkpoints for final test conclusions.",
        "The 40-epoch short runs are used only to choose at most 12 candidates for confirmation.",
        "",
        "## Method Summary",
        "",
        method_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Dataset-wise Selected Models",
        "",
        comp_out.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Notes",
        "",
        "- `selected_source=incumbent` means the existing global UNIV-tuned full model remains best for that loss/dataset.",
        "- `selected_source=confirmed_new` means a dataset-specific candidate was fully retrained and selected.",
        "- Positive reduction/improvement percentages are better for collision metrics.",
    ]
    (REPO_ROOT / "docs" / "Datasetwise_Model_Comparison_K20.md").write_text("\n".join(lines), encoding="utf-8")


def run_smoke(args):
    check_cuda()
    row = make_row(SMOKE_STAGE, "univ", "hinge", 0.30, 0.2, seed=args.seed)
    row["candidate_role"] = "smoke"
    run_manifest([row], max_parallel=1, threads_per_run=args.threads_per_run, num_epochs=2)
    df = evaluate_many(checkpoint_dirs([row]), result_path("datasetwise_smoke_val_k2.csv"), split="val", ksteps=2)
    required = {"Run", "Dataset", "ADE", "FDE", "ColRate_avg", "MeanPenetration"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Smoke eval missing columns: {sorted(missing)}")
    print(df[["Run", "Dataset", "ADE", "FDE", "ColRate_avg", "MeanPenetration"]])


def run_all(args):
    ensure_dirs()
    check_cuda()
    stage_start = time.time()

    baseline_rows = records_from_manifest(result_path("stageA_manifest_local_cuda.csv"))
    incumbent_rows = records_from_manifest(result_path("stageD_manifest.csv"))

    print("[datasetwise] build short manifest", flush=True)
    short_rows = build_short_rows(seed=args.seed)
    write_manifest(short_rows, result_path("datasetwise_short_manifest_k20.csv"))

    print("[datasetwise] short 40-epoch proxy tuning", flush=True)
    short_start = time.time()
    run_manifest(short_rows, max_parallel=args.max_parallel, threads_per_run=args.threads_per_run, num_epochs=args.short_epochs)
    short_elapsed_hours = (time.time() - short_start) / 3600.0

    print("[datasetwise] short validation K=20", flush=True)
    evaluate_many(checkpoint_dirs(short_rows), result_path("datasetwise_short_val_k20.csv"), split="val", ksteps=K_MAIN)

    print("[datasetwise] select short winners", flush=True)
    short_selected = select_short_winners(
        result_path("datasetwise_short_val_k20.csv"),
        result_path("datasetwise_short_manifest_k20.csv"),
        result_path("datasetwise_short_selection_k20.csv"),
    )

    limit = args.confirm_limit_after_long_short if short_elapsed_hours > args.short_time_limit_hours else args.confirm_limit
    print(f"[datasetwise] short_elapsed_hours={short_elapsed_hours:.2f}; full_confirm_limit={limit}", flush=True)
    full_rows = choose_full_confirm_rows(short_selected, limit=limit)
    write_manifest(full_rows, result_path("datasetwise_full_confirm_manifest_k20.csv"))

    print("[datasetwise] full confirmation training", flush=True)
    if full_rows:
        run_manifest(full_rows, max_parallel=args.max_parallel, threads_per_run=args.threads_per_run, num_epochs=args.full_epochs)
        evaluate_many(checkpoint_dirs(full_rows), result_path("datasetwise_full_confirm_val_k20.csv"), split="val", ksteps=K_MAIN)
    else:
        pd.DataFrame().to_csv(result_path("datasetwise_full_confirm_val_k20.csv"), index=False)

    print("[datasetwise] incumbent validation K=20", flush=True)
    evaluate_many(checkpoint_dirs(incumbent_rows), result_path("datasetwise_incumbent_val_k20.csv"), split="val", ksteps=K_MAIN)

    print("[datasetwise] final validation selection", flush=True)
    pool = prepare_full_candidate_pool(
        result_path("datasetwise_incumbent_val_k20.csv"),
        result_path("stageD_manifest.csv"),
        result_path("datasetwise_full_confirm_val_k20.csv"),
        result_path("datasetwise_full_confirm_manifest_k20.csv"),
        result_path("stageA_baseline_val_k20.csv"),
    )
    selected = select_final_models(pool, result_path("datasetwise_final_selected_k20.csv"))
    print(selected[["scene", "loss", "selected_source", "config_string", "accuracy_tradeoff"]])

    final_rows = build_final_manifest(selected, baseline_rows, incumbent_rows, full_rows)
    write_manifest(final_rows, result_path("datasetwise_final_manifest_k20.csv"))

    print("[datasetwise] final test K=20", flush=True)
    expected_runs = [row["tag"] for row in final_rows]
    seed_eval_csv(
        result_path("datasetwise_final_test_k20.csv"),
        expected_runs,
        [result_path("stageA_baseline_test_k20.csv"), result_path("stageD_final_test_k20.csv")],
    )
    evaluate_many(checkpoint_dirs(final_rows), result_path("datasetwise_final_test_k20.csv"), split="test", ksteps=K_MAIN)

    print("[datasetwise] write comparisons", flush=True)
    comp = write_comparison_outputs(
        result_path("datasetwise_final_test_k20.csv"),
        result_path("datasetwise_final_manifest_k20.csv"),
        result_path("datasetwise_final_selected_k20.csv"),
    )
    total_hours = (time.time() - stage_start) / 3600.0
    print(f"[datasetwise] complete total_hours={total_hours:.2f}; comparison_rows={len(comp)}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Run dataset-wise local CUDA K=20 tuning.")
    parser.add_argument("--max_parallel", type=int, default=3)
    parser.add_argument("--threads_per_run", type=int, default=2)
    parser.add_argument("--short_epochs", type=int, default=40)
    parser.add_argument("--full_epochs", type=int, default=250)
    parser.add_argument("--confirm_limit", type=int, default=12)
    parser.add_argument("--confirm_limit_after_long_short", type=int, default=8)
    parser.add_argument("--short_time_limit_hours", type=float, default=14.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--smoke-only", action="store_true")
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
