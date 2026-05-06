"""Generate final-report assets from completed collision-aware experiments.

This script is intentionally non-training. It reads existing CSV/ZIP results
and checkpoints, then writes an Overleaf-ready LaTeX draft plus tables and
figures under reports/independent_report/.
"""
from __future__ import annotations

import io
import math
import os
import pickle
import shutil
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from collision_aware_trajectory_prediction.paths import (
    CHECKPOINT_DIR,
    DATASETS_DIR,
    EXTERNAL_INPUTS_DIR,
    FIGURES_DIR,
    MPLCONFIG_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
)

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = RESULTS_DIR
REPORT = REPORTS_DIR / "independent_report"
REPORT_FIGS = REPORT / "figures"
REPORT_TABLES = REPORT / "tables"
COLAB_ZIP = EXTERNAL_INPUTS_DIR / "collision_colab_runs-20260501T135226Z-3-001.zip"

METHOD_ORDER = [
    "baseline",
    "ecp",
    "hinge",
    "analytic",
    "gauss",
    "exp",
    "inv",
    "social_mask",
    "ttc",
]
POSITIVE_METHODS = ["ecp", "hinge", "analytic", "gauss"]


def ensure_dirs() -> None:
    REPORT.mkdir(exist_ok=True)
    REPORT_FIGS.mkdir(exist_ok=True)
    REPORT_TABLES.mkdir(exist_ok=True)


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def latex_escape(value) -> str:
    s = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in s)


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "--"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return latex_escape(value)
    if not np.isfinite(v):
        return "--"
    return f"{v:.{digits}f}"


def method_sort_key(method: str) -> int:
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else 999


def write_latex_table(path: Path, caption: str, label: str, headers, rows, wide=False) -> None:
    env = "table*" if wide else "table"
    col_spec = "l" + "r" * (len(headers) - 1)
    lines = [
        rf"\begin{{{env}}}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(str(x) for x in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_colab_csv(suffix: str) -> pd.DataFrame:
    require_file(COLAB_ZIP)
    with zipfile.ZipFile(COLAB_ZIP) as zf:
        matches = [name for name in zf.namelist() if name.endswith(suffix)]
        if not matches:
            raise FileNotFoundError(f"{suffix} inside {COLAB_ZIP}")
        with zf.open(matches[0]) as f:
            return pd.read_csv(io.BytesIO(f.read()))


def load_inputs():
    required = [
        EXTERNAL_INPUTS_DIR / "FinalProjectProposal.pdf",
        EXTERNAL_INPUTS_DIR / "FinalProjectProposalFeedback.txt",
        EXTERNAL_INPUTS_DIR / "Group_Project_Description.pdf",
        RESULTS / "datasetwise_method_summary_k20.csv",
        RESULTS / "datasetwise_model_comparison_k20.csv",
        RESULTS / "datasetwise_vs_global_selection_k20.csv",
        RESULTS / "report_vs_baseline_summary_k20.csv",
        RESULTS / "report_method_summary_k20.csv",
        RESULTS / "stageA_baseline_test_k20.csv",
        RESULTS / "stageD_final_test_k20_with_methods.csv",
        RESULTS / "datasetwise_final_test_with_methods_k20.csv",
        RESULTS / "per_scene" / "stageA_baseline_test_k20_per_scene.csv",
        RESULTS / "per_scene" / "stageD_final_test_k20_per_scene.csv",
        RESULTS / "per_scene" / "datasetwise_final_test_k20_per_scene.csv",
    ]
    for path in required:
        require_file(path)

    dw_summary = pd.read_csv(RESULTS / "datasetwise_method_summary_k20.csv")
    dw_models = pd.read_csv(RESULTS / "datasetwise_model_comparison_k20.csv")
    dw_vs_global = pd.read_csv(RESULTS / "datasetwise_vs_global_selection_k20.csv")
    global_summary = pd.read_csv(RESULTS / "report_vs_baseline_summary_k20.csv")
    global_method = pd.read_csv(RESULTS / "report_method_summary_k20.csv")
    stage_a = pd.read_csv(RESULTS / "stageA_baseline_test_k20.csv")
    stage_d = pd.read_csv(RESULTS / "stageD_final_test_k20_with_methods.csv")
    dw_final = pd.read_csv(RESULTS / "datasetwise_final_test_with_methods_k20.csv")
    colab_k20 = read_colab_csv("results/report_method_summary_k20.csv")
    colab_k100_raw = read_colab_csv("results/stageD_final_test_k100_with_methods.csv")
    return {
        "dw_summary": dw_summary,
        "dw_models": dw_models,
        "dw_vs_global": dw_vs_global,
        "global_summary": global_summary,
        "global_method": global_method,
        "stage_a": stage_a,
        "stage_d": stage_d,
        "dw_final": dw_final,
        "colab_k20": colab_k20,
        "colab_k100_raw": colab_k100_raw,
    }


def summarize_colab_k100(raw: pd.DataFrame) -> pd.DataFrame:
    summary = (
        raw.groupby("Method", as_index=False)
        .agg(
            ADE=("ADE", "mean"),
            FDE=("FDE", "mean"),
            ColRate_avg=("ColRate_avg", "mean"),
            MeanPenetration=("MeanPenetration", "mean"),
            MinDist_p10=("MinDist_p10", "mean"),
        )
        .copy()
    )
    base = summary.loc[summary["Method"] == "baseline"].iloc[0]
    summary["ADE_ratio"] = summary["ADE"] / base["ADE"]
    summary["FDE_ratio"] = summary["FDE"] / base["FDE"]
    summary["ColRate_reduction_pct"] = (
        (base["ColRate_avg"] - summary["ColRate_avg"]) / base["ColRate_avg"] * 100.0
    )
    summary["Penetration_reduction_pct"] = (
        (base["MeanPenetration"] - summary["MeanPenetration"])
        / base["MeanPenetration"]
        * 100.0
    )
    summary["MinDist_p10_improvement_pct"] = (
        (summary["MinDist_p10"] - base["MinDist_p10"]) / base["MinDist_p10"] * 100.0
    )
    return summary.sort_values("Method", key=lambda s: s.map(method_sort_key))


def make_tables(data) -> None:
    loss_rows = [
        ["hinge", "quadratic margin when pair distance < d_min", "lambda, d_min", "no", "no"],
        ["exp", "smooth exponential repulsion", "lambda, d_min", "no", "no"],
        ["inv", "inverse-distance repulsion", "lambda, d_min", "no", "no"],
        ["gauss", "Gaussian potential around close pairs", "lambda, d_min", "no", "no"],
        ["ecp", "Monte Carlo expected collision probability", "lambda, d_min, K", "yes", "no"],
        ["analytic", "deterministic Gaussian collision probability proxy", "lambda, d_min, beta", "yes", "no"],
        ["ttc", "time-to-collision for approaching pairs", "lambda, d_min, threshold, beta", "no", "no"],
        ["social_mask", "downweight GT-close social groups", "lambda, d_min, d_group, mask_weight", "no", "yes"],
    ]
    write_latex_table(
        REPORT_TABLES / "loss_design_table.tex",
        "Collision-aware objectives added to the Social-STGCNN likelihood loss.",
        "tab:loss-design",
        ["Loss", "Collision signal", "Key hyperparameters", "Distribution", "GT grouping"],
        [[latex_escape(x) for x in row] for row in loss_rows],
        wide=True,
    )

    dw = data["dw_summary"].copy()
    dw["sort"] = dw["Method"].map(method_sort_key)
    dw = dw.sort_values("sort")
    rows = []
    for _, r in dw.iterrows():
        rows.append(
            [
                latex_escape(r["Method"]),
                fmt(r["ADE_ratio"], 3),
                fmt(r["FDE_ratio"], 3),
                fmt(r["ColRate_reduction_pct"], 2),
                fmt(r["Penetration_reduction_pct"], 2),
                fmt(r["MinDist_p10_improvement_pct"], 2),
            ]
        )
    write_latex_table(
        REPORT_TABLES / "main_datasetwise_table.tex",
        "Main test results for dataset-wise selected full 250-epoch models. Ratios below 1.0 are better for ADE/FDE; positive percentages are better for collision metrics.",
        "tab:main-datasetwise",
        ["Method", "ADE ratio", "FDE ratio", "ColRate red. %", "Pen. red. %", "MinDist-p10 +%"],
        rows,
        wide=True,
    )

    global_df = data["global_summary"].rename(
        columns={
            "ColRate_reduction_pct": "Global ColRate",
            "Penetration_reduction_pct": "Global Pen",
            "MinDist_p10_improvement_pct": "Global MinDist",
        }
    )
    dw_df = data["dw_summary"].rename(
        columns={
            "ColRate_reduction_pct": "Dataset ColRate",
            "Penetration_reduction_pct": "Dataset Pen",
            "MinDist_p10_improvement_pct": "Dataset MinDist",
        }
    )
    confirmed = (
        data["dw_models"].assign(is_confirmed=lambda x: x["selected_source"].eq("confirmed_new"))
        .groupby("Method", as_index=False)["is_confirmed"]
        .sum()
        .rename(columns={"is_confirmed": "Full confirmations"})
    )
    merged = (
        global_df[["Method", "Global ColRate", "Global Pen", "Global MinDist"]]
        .merge(dw_df[["Method", "Dataset ColRate", "Dataset Pen", "Dataset MinDist"]], on="Method")
        .merge(confirmed, on="Method", how="left")
    )
    merged["sort"] = merged["Method"].map(method_sort_key)
    merged = merged[merged["Method"] != "baseline"].sort_values("sort")
    rows = []
    for _, r in merged.iterrows():
        rows.append(
            [
                latex_escape(r["Method"]),
                fmt(r["Global ColRate"], 2),
                fmt(r["Dataset ColRate"], 2),
                fmt(r["Dataset Pen"], 2),
                fmt(r["Dataset MinDist"], 2),
                str(int(r["Full confirmations"] if np.isfinite(r["Full confirmations"]) else 0)),
            ]
        )
    write_latex_table(
        REPORT_TABLES / "global_vs_datasetwise_table.tex",
        "Global UNIV-tuned selection versus dataset-wise selection. Dataset-wise tuning mostly confirms the same winners while adding a few scene-specific full confirmations.",
        "tab:global-vs-datasetwise",
        ["Method", "Global ColRate red. %", "Dataset ColRate red. %", "Dataset Pen. red. %", "Dataset MinDist +%", "New full models"],
        rows,
        wide=True,
    )

    k100 = summarize_colab_k100(data["colab_k100_raw"])
    rows = []
    for _, r in k100.iterrows():
        if r["Method"] == "baseline":
            continue
        rows.append(
            [
                latex_escape(r["Method"]),
                fmt(r["ADE_ratio"], 3),
                fmt(r["FDE_ratio"], 3),
                fmt(r["ColRate_reduction_pct"], 2),
                fmt(r["Penetration_reduction_pct"], 2),
                fmt(r["MinDist_p10_improvement_pct"], 2),
            ]
        )
    write_latex_table(
        REPORT_TABLES / "colab_k100_table.tex",
        "Colab K=100 reproduction summary. These runs are used as a sensitivity check rather than the main claim.",
        "tab:colab-k100",
        ["Method", "ADE ratio", "FDE ratio", "ColRate red. %", "Pen. red. %", "MinDist-p10 +%"],
        rows,
        wide=True,
    )

    scene = data["dw_models"].copy()
    scene["score"] = (
        scene["ColRate_avg_reduction_pct_vs_baseline"].fillna(0.0)
        + scene["MeanPenetration_reduction_pct_vs_baseline"].fillna(0.0)
        + scene["MinDist_p10_improvement_pct_vs_baseline"].fillna(0.0)
    )
    scene = scene.sort_values(["Dataset", "score"], ascending=[True, False])
    best = scene.groupby("Dataset", as_index=False).first()
    rows = []
    for _, r in best.iterrows():
        rows.append(
            [
                latex_escape(r["Dataset"]),
                latex_escape(r["Method"]),
                fmt(r["ADE_ratio_vs_baseline"], 3),
                fmt(r["FDE_ratio_vs_baseline"], 3),
                fmt(r["ColRate_avg_reduction_pct_vs_baseline"], 2),
                fmt(r["MeanPenetration_reduction_pct_vs_baseline"], 2),
                fmt(r["MinDist_p10_improvement_pct_vs_baseline"], 2),
            ]
        )
    write_latex_table(
        REPORT_TABLES / "per_dataset_best_table.tex",
        "Best dataset-wise safety tradeoff per scene using a simple sum of collision-rate, penetration, and MinDist-p10 improvements. Positive collision columns are better.",
        "tab:per-dataset-best",
        ["Dataset", "Selected loss", "ADE ratio", "FDE ratio", "ColRate red. %", "Pen. red. %", "MinDist-p10 +%"],
        rows,
        wide=True,
    )


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_method_overview() -> None:
    fig, ax = plt.subplots(figsize=(9, 3.3))
    ax.axis("off")

    boxes = [
        (0.02, 0.58, 0.19, 0.27, "Observed\ntrajectories\n8 steps", "#dbeafe"),
        (0.27, 0.58, 0.22, 0.27, "Social-STGCNN\nspatio-temporal\ngraph conv", "#e0f2fe"),
        (0.56, 0.58, 0.19, 0.27, "Gaussian future\nrelative motion\n12 steps", "#dcfce7"),
        (0.78, 0.58, 0.19, 0.27, "K sampled\ntrajectories\nADE/FDE", "#fef9c3"),
        (0.56, 0.13, 0.41, 0.25, "Collision-aware auxiliary loss\npairwise distance, penetration, probability, or TTC", "#fee2e2"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(
            plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#334155", linewidth=1.1)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", weight="bold")

    arrows = [
        ((0.21, 0.715), (0.27, 0.715)),
        ((0.49, 0.715), (0.56, 0.715)),
        ((0.75, 0.715), (0.78, 0.715)),
        ((0.655, 0.58), (0.655, 0.38)),
        ((0.56, 0.255), (0.39, 0.58)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.3, color="#334155"))

    ax.text(0.28, 0.2, r"$\mathcal{L} = \mathcal{L}_{NLL} + \lambda \mathcal{L}_{collision}$", fontsize=13)
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "method_overview.png", bbox_inches="tight")
    plt.close(fig)


def make_summary_figures(data) -> None:
    set_plot_style()
    dw = data["dw_summary"].copy()
    dw = dw.sort_values("Method", key=lambda s: s.map(method_sort_key))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = ["#64748b" if m == "ttc" else "#2563eb" if m in POSITIVE_METHODS else "#14b8a6" for m in dw["Method"]]
    sizes = np.clip(dw["Penetration_reduction_pct"].abs() * 18 + 60, 50, 260)
    ax.scatter(dw["ADE_ratio"], dw["ColRate_reduction_pct"], s=sizes, c=colors, alpha=0.85, edgecolor="white")
    ax.axvline(1.0, color="#94a3b8", lw=1, ls="--")
    ax.axhline(0.0, color="#94a3b8", lw=1, ls="--")
    for _, r in dw.iterrows():
        ax.annotate(r["Method"], (r["ADE_ratio"], r["ColRate_reduction_pct"]), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("ADE ratio vs. same-configuration baseline")
    ax.set_ylabel("Collision-rate reduction (%)")
    ax.set_title("Accuracy-safety tradeoff, dataset-wise final models")
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "accuracy_safety_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    metric_df = dw.melt(
        id_vars=["Method"],
        value_vars=["ColRate_reduction_pct", "Penetration_reduction_pct", "MinDist_p10_improvement_pct"],
        var_name="Metric",
        value_name="Improvement",
    )
    metric_df["Metric"] = metric_df["Metric"].replace(
        {
            "ColRate_reduction_pct": "ColRate red.",
            "Penetration_reduction_pct": "Penetration red.",
            "MinDist_p10_improvement_pct": "MinDist-p10 +",
        }
    )
    pivot = metric_df.pivot(index="Method", columns="Metric", values="Improvement").loc[
        [m for m in METHOD_ORDER if m in set(dw["Method"])]
    ]
    pivot.plot(kind="bar", ax=ax, width=0.82, color=["#2563eb", "#ef4444", "#14b8a6"])
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_ylabel("Improvement vs. baseline (%)")
    ax.set_xlabel("")
    ax.set_title("Collision-risk metrics improve most for ecp, hinge, analytic, and gauss")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "collision_metric_bars.png", bbox_inches="tight")
    plt.close(fig)

    baseline = data["stage_a"].copy()
    baseline["Method"] = "baseline"
    selected = data["dw_final"].copy()
    plot_df = pd.concat(
        [
            baseline[["Dataset", "Method", "ColRate_avg", "MinDist_p10", "MeanPenetration"]],
            selected[["Dataset", "Method", "ColRate_avg", "MinDist_p10", "MeanPenetration"]],
        ],
        ignore_index=True,
    )
    methods_for_plot = ["baseline", "ecp", "hinge", "analytic", "gauss", "ttc"]
    plot_df = plot_df[plot_df["Method"].isin(methods_for_plot)].copy()
    plot_df["Method"] = pd.Categorical(plot_df["Method"], categories=methods_for_plot, ordered=True)
    plot_df["Dataset"] = pd.Categorical(plot_df["Dataset"], categories=["eth", "hotel", "univ", "zara1", "zara2"], ordered=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for method in methods_for_plot:
        sub = plot_df[plot_df["Method"] == method].sort_values("Dataset")
        ax.plot(sub["Dataset"].astype(str), sub["ColRate_avg"], marker="o", label=method)
    ax.set_ylabel("Collision rate")
    ax.set_xlabel("Dataset")
    ax.set_title("Collision rate varies strongly by scene")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "colrate_by_dataset_clean.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for method in methods_for_plot:
        sub = plot_df[plot_df["Method"] == method].sort_values("Dataset")
        ax.plot(sub["Dataset"].astype(str), sub["MinDist_p10"], marker="o", label=method)
    ax.set_ylabel("10th percentile minimum pair distance (m)")
    ax.set_xlabel("Dataset")
    ax.set_title("Low-percentile distance captures tail collision risk")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "mindist_p10_by_dataset_clean.png", bbox_inches="tight")
    plt.close(fig)

    for src in [
        FIGURES_DIR / "ade_vs_mean_penetration_k20.png",
        FIGURES_DIR / "colrate_by_dataset_k20.png",
        FIGURES_DIR / "mindist_p10_by_dataset_k20.png",
    ]:
        if src.exists():
            shutil.copy2(src, REPORT_FIGS / src.name)

    heat = data["dw_models"].copy()
    datasets = ["eth", "hotel", "univ", "zara1", "zara2"]
    methods = [m for m in METHOD_ORDER if m != "baseline" and m in set(heat["Method"])]
    heat_pivot = (
        heat.pivot(index="Method", columns="Dataset", values="ColRate_avg_reduction_pct_vs_baseline")
        .reindex(index=methods, columns=datasets)
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    vmax = np.nanmax(np.abs(heat_pivot.to_numpy()))
    vmax = max(float(vmax), 1.0)
    im = ax.imshow(heat_pivot.to_numpy(), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([d.upper() for d in datasets])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    for i, method in enumerate(methods):
        for j, dataset in enumerate(datasets):
            val = heat_pivot.loc[method, dataset]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("Collision-rate reduction is scene dependent")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Reduction vs. baseline (%)")
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "dataset_method_colrate_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    k100 = summarize_colab_k100(data["colab_k100_raw"])
    sens = dw[["Method", "ColRate_reduction_pct"]].rename(
        columns={"ColRate_reduction_pct": "Local K=20 dataset-wise"}
    ).merge(
        k100[["Method", "ColRate_reduction_pct"]].rename(
            columns={"ColRate_reduction_pct": "Colab K=100"}
        ),
        on="Method",
        how="inner",
    )
    sens = sens[sens["Method"].isin(methods)].copy()
    sens["sort"] = sens["Method"].map(method_sort_key)
    sens = sens.sort_values("sort")
    x = np.arange(len(sens))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - width / 2, sens["Local K=20 dataset-wise"], width, label="Local K=20", color="#2563eb")
    ax.bar(x + width / 2, sens["Colab K=100"], width, label="Colab K=100", color="#f97316")
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sens["Method"], rotation=25, ha="right")
    ax.set_ylabel("Collision-rate reduction (%)")
    ax.set_title("Sampling-budget sensitivity: K=100 stresses rare unsafe samples")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "k20_k100_colrate_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    source = data["dw_models"].copy()
    source_counts = (
        source.groupby(["Method", "selected_source"]).size().unstack(fill_value=0)
        .reindex([m for m in methods if m in set(source["Method"])])
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    bottom = np.zeros(len(source_counts))
    colors = {"incumbent": "#94a3b8", "confirmed_new": "#22c55e"}
    for col in ["incumbent", "confirmed_new"]:
        vals = source_counts[col].to_numpy() if col in source_counts.columns else np.zeros(len(source_counts))
        ax.bar(source_counts.index, vals, bottom=bottom, color=colors[col], label=col.replace("_", " "))
        bottom += vals
    ax.set_ylim(0, 5.3)
    ax.set_ylabel("Datasets selected")
    ax.set_title("Dataset-wise search mostly confirms global winners")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(REPORT_FIGS / "datasetwise_selection_sources.png", bbox_inches="tight")
    plt.close(fig)


@dataclass
class CaseSpec:
    dataset: str
    scene_step: int
    method: str
    method_run: str
    source: str

    @property
    def baseline_run(self) -> str:
        return f"localA-{self.dataset}-none-lam0p0-d0p2-seed0"


def _as_scene_array(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    return arr


def sample_checkpoint_scene(run: str, scene_step: int, k: int = 20, seed: int = 7):
    import torch
    import torch.distributions.multivariate_normal as torchdist
    from torch.utils.data import DataLoader

    from collision_aware_trajectory_prediction.metrics import nodes_rel_to_nodes_abs, seq_to_nodes
    from collision_aware_trajectory_prediction.model import social_stgcnn
    from collision_aware_trajectory_prediction.utils import TrajectoryDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = CHECKPOINT_DIR / run
    require_file(ckpt_dir / "args.pkl")
    require_file(ckpt_dir / "val_best.pth")
    with open(ckpt_dir / "args.pkl", "rb") as f:
        args = pickle.load(f)

    dset = TrajectoryDataset(
        str(DATASETS_DIR / args.dataset / "test"),
        obs_len=args.obs_seq_len,
        pred_len=args.pred_seq_len,
        skip=1,
        norm_lap_matr=True,
    )
    loader = DataLoader(dset, batch_size=1, shuffle=False, num_workers=0)
    model = social_stgcnn(
        n_stgcnn=args.n_stgcnn,
        n_txpcnn=args.n_txpcnn,
        output_feat=args.output_size,
        seq_len=args.obs_seq_len,
        kernel_size=args.kernel_size,
        pred_seq_len=args.pred_seq_len,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "val_best.pth", map_location=device))
    model.eval()

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            if step != scene_step:
                continue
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

            obs_abs = _as_scene_array(seq_to_nodes(obs_traj.data.cpu().numpy().copy()))[:, :num_objs, :]
            start_pos = obs_abs[-1].copy()
            gt_abs = nodes_rel_to_nodes_abs(V_tr.data.cpu().numpy().copy(), start_pos.copy())
            gt_abs = _as_scene_array(gt_abs)[:, :num_objs, :]
            samples = []
            for _ in range(k):
                sampled_rel = mvn.sample()
                sampled_abs = nodes_rel_to_nodes_abs(sampled_rel.data.cpu().numpy().copy(), start_pos.copy())
                samples.append(_as_scene_array(sampled_abs)[:, :num_objs, :])
            samples = np.stack(samples, axis=0)
            err = np.sqrt(((samples - gt_abs[None, ...]) ** 2).sum(-1)).mean(axis=(1, 2))
            return {
                "obs": obs_abs,
                "gt": gt_abs,
                "samples": samples,
                "best_index": int(np.argmin(err)),
            }
    raise ValueError(f"Scene step {scene_step} not found for {run}")


def get_case_metrics(case: CaseSpec, data) -> dict:
    if case.source == "global":
        base_ps = pd.read_csv(RESULTS / "per_scene" / "stageD_final_test_k20_per_scene.csv")
        method_ps = pd.read_csv(RESULTS / "per_scene" / "stageD_final_test_k20_per_scene.csv")
    else:
        base_ps = pd.read_csv(RESULTS / "per_scene" / "stageA_baseline_test_k20_per_scene.csv")
        method_ps = pd.read_csv(RESULTS / "per_scene" / "datasetwise_final_test_k20_per_scene.csv")
    base_row = base_ps[
        (base_ps["Dataset"] == case.dataset)
        & (base_ps["SceneStep"] == case.scene_step)
        & (base_ps["Run"] == case.baseline_run)
    ].iloc[0]
    method_row = method_ps[
        (method_ps["Dataset"] == case.dataset)
        & (method_ps["SceneStep"] == case.scene_step)
        & (method_ps["Run"] == case.method_run)
    ].iloc[0]
    return {
        "base_col": float(base_row["ColRate_avg"]),
        "method_col": float(method_row["ColRate_avg"]),
        "base_pen": float(base_row["MeanPenetration"]),
        "method_pen": float(method_row["MeanPenetration"]),
        "base_mind10": float(base_row["MinDist_p10"]),
        "method_mind10": float(method_row["MinDist_p10"]),
        "gt_col": float(base_row["GT_ColRate_avg"]),
        "num_agents": int(base_row["NumAgents"]),
    }


def plot_panel(ax, data, color: str, title: str):
    obs = data["obs"]
    gt = data["gt"]
    samples = data["samples"]
    best = samples[data["best_index"]]
    for k in range(samples.shape[0]):
        for n in range(samples.shape[2]):
            ax.plot(samples[k, :, n, 0], samples[k, :, n, 1], color=color, alpha=0.08, lw=0.8)
    for n in range(obs.shape[1]):
        ax.plot(obs[:, n, 0], obs[:, n, 1], color="#111827", lw=1.4, marker="o", ms=2.2)
        ax.plot(gt[:, n, 0], gt[:, n, 1], color="#16a34a", lw=1.3, ls="--")
        ax.plot(best[:, n, 0], best[:, n, 1], color=color, lw=1.9)
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def make_trajectory_cases(data) -> None:
    cases = [
        CaseSpec("hotel", 243, "ecp", "localD-hotel-ecp-lam0p1-d0p2-ecp_k10p0-seed0", "global"),
        CaseSpec("zara2", 692, "hinge", "localD-zara2-hinge-lam0p3-d0p2-seed0", "global"),
        CaseSpec("hotel", 183, "gauss", "dwF-hotel-gauss-lam0p1-d0p2-seed0", "datasetwise"),
    ]
    summaries = []
    for idx, case in enumerate(cases, start=1):
        try:
            base_data = sample_checkpoint_scene(case.baseline_run, case.scene_step, k=20, seed=idx * 17)
            method_data = sample_checkpoint_scene(case.method_run, case.scene_step, k=20, seed=idx * 17)
            metrics = get_case_metrics(case, data)
        except Exception as exc:
            summaries.append(f"- Case {idx} skipped: {exc}")
            continue

        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharex=True, sharey=True)
        plot_panel(axes[0], base_data, "#dc2626", "Baseline")
        plot_panel(axes[1], method_data, "#2563eb", f"{case.method} loss")
        fig.suptitle(
            f"{case.dataset.upper()} scene {case.scene_step}: ColRate {metrics['base_col']:.2f} -> {metrics['method_col']:.2f}, "
            f"MeanPen {metrics['base_pen']:.3f} -> {metrics['method_pen']:.3f}",
            y=0.98,
            fontsize=10,
        )
        axes[0].text(0.01, 0.02, "black: observed, green: GT, red/blue: sampled futures", transform=axes[0].transAxes, fontsize=7)
        fig.tight_layout()
        out = REPORT_FIGS / f"trajectory_case_{idx}_{case.dataset}_{case.method}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        summaries.append(
            f"- Case {idx}: {case.dataset} step {case.scene_step}, {case.method}, "
            f"ColRate {metrics['base_col']:.2f}->{metrics['method_col']:.2f}, "
            f"MeanPen {metrics['base_pen']:.4f}->{metrics['method_pen']:.4f}, "
            f"MinDist-p10 {metrics['base_mind10']:.3f}->{metrics['method_mind10']:.3f}, "
            f"GT ColRate {metrics['gt_col']:.2f}."
        )
    (REPORT / "trajectory_case_summary.md").write_text("\n".join(summaries) + "\n", encoding="utf-8")


def metric_lookup(df: pd.DataFrame, method: str, col: str) -> float:
    return float(df.loc[df["Method"] == method, col].iloc[0])


def write_bib() -> None:
    bib = r"""
@inproceedings{alahi2016sociallstm,
  title={Social LSTM: Human Trajectory Prediction in Crowded Spaces},
  author={Alahi, Alexandre and Goel, Kratarth and Ramanathan, Vignesh and Robicquet, Alexandre and Fei-Fei, Li and Savarese, Silvio},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  year={2016}
}

@inproceedings{gupta2018socialgan,
  title={Social GAN: Socially Acceptable Trajectories with Generative Adversarial Networks},
  author={Gupta, Agrim and Johnson, Justin and Fei-Fei, Li and Savarese, Silvio and Alahi, Alexandre},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  year={2018}
}

@inproceedings{kosaraju2019socialbigat,
  title={Social-BiGAT: Multimodal Trajectory Forecasting using Bicycle-GAN and Graph Attention Networks},
  author={Kosaraju, Vineet and Sadeghian, Amir and Martin-Martin, Roberto and Reid, Ian and Rezatofighi, Hamid and Savarese, Silvio},
  booktitle={Advances in Neural Information Processing Systems},
  year={2019}
}

@inproceedings{mohamed2020socialstgcnn,
  title={Social-STGCNN: A Social Spatio-Temporal Graph Convolutional Neural Network for Human Trajectory Prediction},
  author={Mohamed, Abduallah and Qian, Kun and Elhoseiny, Mohamed and Claudel, Christian},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2020}
}

@inproceedings{pellegrini2009eth,
  title={You'll Never Walk Alone: Modeling Social Behavior for Multi-target Tracking},
  author={Pellegrini, Stefano and Ess, Andreas and Schindler, Konrad and Van Gool, Luc},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision},
  year={2009}
}

@inproceedings{lerner2007crowds,
  title={Crowds by Example},
  author={Lerner, Alon and Chrysanthou, Yiorgos and Lischinski, Dani},
  booktitle={Computer Graphics Forum},
  year={2007}
}
"""
    (REPORT / "references.bib").write_text(textwrap.dedent(bib).strip() + "\n", encoding="utf-8")


def write_main_tex(data) -> None:
    dw = data["dw_summary"]
    ecp_col = metric_lookup(dw, "ecp", "ColRate_reduction_pct")
    ecp_pen = metric_lookup(dw, "ecp", "Penetration_reduction_pct")
    ecp_ade = metric_lookup(dw, "ecp", "ADE_ratio")
    ecp_fde = metric_lookup(dw, "ecp", "FDE_ratio")
    hinge_col = metric_lookup(dw, "hinge", "ColRate_reduction_pct")
    hinge_pen = metric_lookup(dw, "hinge", "Penetration_reduction_pct")
    hinge_min = metric_lookup(dw, "hinge", "MinDist_p10_improvement_pct")
    analytic_col = metric_lookup(dw, "analytic", "ColRate_reduction_pct")
    ttc_col = metric_lookup(dw, "ttc", "ColRate_reduction_pct")
    ttc_pen = metric_lookup(dw, "ttc", "Penetration_reduction_pct")

    main = rf"""
\documentclass[10pt,twocolumn]{{article}}
\usepackage[margin=0.75in]{{geometry}}
\usepackage{{times}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}
\usepackage{{caption}}
\usepackage{{subcaption}}
\usepackage{{hyperref}}
\usepackage{{xcolor}}
\usepackage{{microtype}}

\title{{Collision-Aware Losses for Social-STGCNN Trajectory Prediction}}
\author{{CS 7643 Final Project}}
\date{{}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Average and final displacement errors are the standard metrics for pedestrian trajectory prediction, but they do not directly penalize physically implausible futures where pedestrians overlap. We study whether collision-aware training objectives can improve the social plausibility of Social-STGCNN predictions without sacrificing ADE/FDE. Keeping the Social-STGCNN backbone and training protocol fixed, we add eight auxiliary collision losses and evaluate them on ETH/UCY. Our best dataset-wise selected models preserve accuracy while reducing predicted collision risk: ECP reduces collision rate by {ecp_col:.2f}\% and mean penetration by {ecp_pen:.2f}\% with ADE/FDE ratios of {ecp_ade:.3f}/{ecp_fde:.3f}, while hinge loss reduces collision rate by {hinge_col:.2f}\%, mean penetration by {hinge_pen:.2f}\%, and improves the 10th-percentile minimum distance by {hinge_min:.2f}\%. We also find that not all collision cues are reliable: the TTC-only loss improves ADE/FDE but worsens aggregate collision metrics. These results suggest that collision-aware objectives are useful, but their design matters.
\end{{abstract}}

\section{{Introduction}}
Trajectory forecasting is often evaluated with average displacement error (ADE) and final displacement error (FDE). These metrics are necessary, but not sufficient for crowded pedestrian scenes: a model can achieve a low Euclidean error while sampling trajectories in which people unrealistically overlap. This failure is especially important for robotics and navigation systems, where a forecast is not only a point estimate but also a risk signal.

Our original proposal emphasized graph attention models for social interaction. The project feedback correctly noted that Social-STGCNN had already been compared against graph-attention baselines, including Social-BiGAT. We therefore refined the contribution. Instead of re-running a model-family comparison, we keep Social-STGCNN as the fixed backbone and ask a narrower question: can collision-aware training losses reduce predicted collision risk while maintaining the ADE/FDE performance of a same-configuration baseline?

The answer is cautiously yes. Several losses improve collision metrics without a meaningful accuracy penalty, but the gains are scene-dependent and loss-dependent. This makes the project less of a leaderboard exercise and more of an objective-design study.

\section{{Related Work}}
Pedestrian trajectory prediction has progressed from recurrent social pooling models such as Social-LSTM~\cite{{alahi2016sociallstm}} to generative models such as Social-GAN~\cite{{gupta2018socialgan}} and graph-based interaction models. Social-BiGAT combines graph attention with a Bicycle-GAN style multimodal generator~\cite{{kosaraju2019socialbigat}}. Social-STGCNN models pedestrians as a spatio-temporal graph and predicts a bivariate Gaussian future distribution~\cite{{mohamed2020socialstgcnn}}. ETH/UCY scenes remain common benchmarks for this setting~\cite{{pellegrini2009eth,lerner2007crowds}}.

These models primarily optimize trajectory likelihood or displacement accuracy. Our work is complementary: we do not propose a new backbone. We add an explicit collision-risk objective to the Social-STGCNN training loss and evaluate whether that objective changes the sampled futures in ways that ADE/FDE alone cannot capture.

\section{{Method}}
We use the Social-STGCNN architecture and preserve the original-style training configuration: 8 observed positions, 12 predicted positions, Gaussian relative-displacement output, 250 epochs, SGD with learning rate 0.01, StepLR schedule with decay step 150, one ST-GCNN layer, five TXP-CNN layers, kernel size 3, and seed 0. The baseline minimizes the negative log-likelihood loss. Each collision-aware model minimizes
\begin{{equation}}
\mathcal{{L}} = \mathcal{{L}}_{{NLL}} + \lambda \mathcal{{L}}_{{collision}}.
\end{{equation}}

\input{{tables/loss_design_table.tex}}

The losses fall into three groups. Distance-barrier losses (hinge, exponential, inverse, and Gaussian potentials) penalize close predicted mean trajectories. Probabilistic losses use the predicted Gaussian distribution, either through Monte Carlo expected collision probability (ECP) or an analytic approximation of pairwise collision probability. Dynamic and semantic variants include time-to-collision (TTC), which only penalizes approaching pairs, and a social mask that downweights ground-truth-close pairs that may correspond to legitimate groups.

We evaluate with ADE/FDE and collision-specific metrics. Collision rate is the fraction of sampled futures with at least one pair closer than 0.2m. Mean penetration measures how deeply a pair intrudes below the threshold. Excess collision rate subtracts the ground-truth collision rate, which matters for very dense scenes such as UNIV. MinDist-p10 is the 10th percentile of the global minimum pairwise distance across samples, highlighting tail risk.

\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{figures/method_overview.png}}
\caption{{Training overview. The backbone remains Social-STGCNN; the added component is an auxiliary collision-aware loss applied to predicted future distributions or mean trajectories.}}
\label{{fig:overview}}
\end{{figure}}

\section{{Experiments}}
We evaluate on the five ETH/UCY scenes: ETH, Hotel, Univ, Zara1, and Zara2. All final claims use full 250-epoch checkpoints and K=20 stochastic samples at test time, matching the common Social-STGCNN evaluation setup.

We ran three complementary studies. First, a local global tuning study selected one hyperparameter configuration per loss on UNIV validation and evaluated those configurations on all five test scenes. Second, a dataset-wise tuning study used 120 short 40-epoch screening runs and up to 12 full 250-epoch confirmations; final results use only the full checkpoints. Third, a Colab reproduction with K=20 and K=100 provides an additional sensitivity check under a separate runtime environment. The main result table uses the dataset-wise full models.

\section{{Results}}
\input{{tables/main_datasetwise_table.tex}}

Table~\ref{{tab:main-datasetwise}} supports the central claim. ECP has the strongest collision-rate reduction at {ecp_col:.2f}\% while essentially matching baseline ADE/FDE. Hinge has the best penetration reduction and tail-distance improvement, reducing mean penetration by {hinge_pen:.2f}\% and increasing MinDist-p10 by {hinge_min:.2f}\%. Analytic and Gaussian losses form a second strong group, with analytic reducing collision rate by {analytic_col:.2f}\% while also improving ADE/FDE ratios.

\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{figures/accuracy_safety_tradeoff.png}}
\caption{{Dataset-wise final models. Good methods lie above the horizontal zero line while staying near or left of ADE ratio 1.0. TTC illustrates that better ADE/FDE can still coincide with worse collision risk.}}
\label{{fig:tradeoff}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{figures/collision_metric_bars.png}}
\caption{{Collision-risk metric improvements relative to the same-configuration baseline. Positive values are better.}}
\label{{fig:bars}}
\end{{figure}}

The negative result is also informative. TTC improves ADE/FDE but changes collision rate by {ttc_col:.2f}\% and penetration by {ttc_pen:.2f}\%, meaning it is worse than baseline on those safety metrics. A likely explanation is that an approaching-pair criterion is too local: it reacts to relative velocity but does not guarantee a useful spatial margin across the sampled future distribution.

\input{{tables/global_vs_datasetwise_table.tex}}

Dataset-wise tuning does not overturn the global result; it mostly reinforces it. ECP, hinge, analytic, and Gaussian losses remain the most useful safety-oriented choices. However, the dataset-wise table is useful because it shows where global tuning is too coarse. Some scenes, especially Hotel and ETH, contain clearer cases where the ground truth keeps people separated and a collision penalty can cleanly reduce overlap. UNIV is different: pedestrians are densely packed, and even the ground-truth minimum distances are often small. For that scene, raw collision rate should not be read as a standalone safety score; excess collision and penetration are more meaningful because they discount collisions already present in the labeled future.

\input{{tables/per_dataset_best_table.tex}}

\begin{{figure*}}[t]
\centering
\begin{{subfigure}}{{0.48\linewidth}}
\includegraphics[width=\linewidth]{{figures/colrate_by_dataset_clean.png}}
\caption{{Collision rate by scene.}}
\end{{subfigure}}
\hfill
\begin{{subfigure}}{{0.48\linewidth}}
\includegraphics[width=\linewidth]{{figures/mindist_p10_by_dataset_clean.png}}
\caption{{Tail minimum distance by scene.}}
\end{{subfigure}}
\caption{{Per-scene metrics reveal why aggregate averages are not enough. UNIV is dense and collision-heavy, while Hotel/ETH contain clearer low-collision ground truth cases.}}
\label{{fig:per-dataset}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\begin{{subfigure}}{{0.59\linewidth}}
\includegraphics[width=\linewidth]{{figures/dataset_method_colrate_heatmap.png}}
\caption{{Collision-rate reduction by dataset and loss.}}
\end{{subfigure}}
\hfill
\begin{{subfigure}}{{0.36\linewidth}}
\includegraphics[width=\linewidth]{{figures/datasetwise_selection_sources.png}}
\caption{{How often dataset-wise search changed the global incumbent.}}
\end{{subfigure}}
\caption{{Dataset-wise diagnostics. The heatmap shows that there is no universally dominant loss for every scene, but the same family of losses repeatedly appears near the top. Most final selections remain the global incumbent, so dataset-wise search acts as a conservative refinement rather than a wholesale re-selection.}}
\label{{fig:datasetwise-diagnostics}}
\end{{figure*}}

\paragraph{{Why the winning losses help.}}
The most successful losses share a common property: they define a spatial margin over the whole predicted future rather than only optimizing the final endpoint. Hinge and Gaussian losses are simple mean-trajectory potentials, but they still alter the training signal at every future step and every pedestrian pair. ECP and analytic losses go further by using the predicted Gaussian uncertainty, which is important because Social-STGCNN is evaluated through sampled futures rather than only its mean path. In contrast, TTC only fires for approaching pairs and can miss cases where sampled trajectories overlap due to uncertainty or lateral spread. This explains why TTC can improve ADE/FDE while failing the collision metrics.

\section{{Qualitative Cases}}
\begin{{figure*}}[t]
\centering
\begin{{subfigure}}{{0.32\linewidth}}
\includegraphics[width=\linewidth]{{figures/trajectory_case_1_hotel_ecp.png}}
\caption{{Hotel, ECP.}}
\end{{subfigure}}
\hfill
\begin{{subfigure}}{{0.32\linewidth}}
\includegraphics[width=\linewidth]{{figures/trajectory_case_2_zara2_hinge.png}}
\caption{{Zara2, hinge.}}
\end{{subfigure}}
\hfill
\begin{{subfigure}}{{0.32\linewidth}}
\includegraphics[width=\linewidth]{{figures/trajectory_case_3_hotel_gauss.png}}
\caption{{Hotel, Gaussian.}}
\end{{subfigure}}
\caption{{Qualitative examples. Black is observed history, green dashed is ground truth, red is baseline sampled futures, and blue is collision-aware sampled futures. The examples were selected where baseline samples frequently collide while ground truth does not.}}
\label{{fig:cases}}
\end{{figure*}}

The qualitative plots show the metric-level effect directly. Collision-aware losses do not simply move all pedestrians away from each other; in the successful cases they reduce the densest overlapping samples while preserving the broad direction of travel. This is why ADE/FDE can remain close to baseline while penetration and collision rate improve.

\section{{Colab Reproduction and Limitations}}
The Colab experiments reproduce the overall setup in a separate environment and include K=100 evaluation. They are directionally useful but less clean than the local dataset-wise study because their selected hyperparameters differ and K=100 stresses rare samples more heavily. Table~\ref{{tab:colab-k100}} summarizes the K=100 sensitivity check, and Fig.~\ref{{fig:k-sensitivity}} compares the main local K=20 reductions with the Colab K=100 reductions.

\begin{{figure}}[t]
\centering
\includegraphics[width=\linewidth]{{figures/k20_k100_colrate_sensitivity.png}}
\caption{{K=20 versus K=100 collision-rate reductions. K=100 samples more low-probability futures, so collision-rate gains can shrink or reverse even when K=20 is favorable.}}
\label{{fig:k-sensitivity}}
\end{{figure}}

\input{{tables/colab_k100_table.tex}}

The mixed K=100 behavior suggests that future work should tune objectives with the final sampling budget in mind. A loss that improves the most likely or best-of-20 samples may not sufficiently suppress rare unsafe samples in a best-of-100 evaluation. This does not invalidate the K=20 result, but it reframes it: our current losses improve the standard Social-STGCNN evaluation regime, while stronger distribution-tail control would be needed for applications that care about very rare sampled collisions.

The main limitations are single-seed evaluation, a fixed 0.2m collision threshold, and a finite tuning budget. We also evaluate physical plausibility only through trajectory geometry, not through video-calibrated body size or downstream planning outcomes. Finally, the social-mask loss uses ground-truth grouping information during training, which is acceptable as supervision but should be interpreted differently from purely prediction-based losses.

\section{{Conclusion}}
Adding explicit collision-aware objectives to Social-STGCNN can reduce predicted collision risk without materially harming ADE/FDE. The strongest evidence comes from ECP, hinge, analytic, and Gaussian losses, while TTC shows that not every intuitive safety cue improves sampled trajectory safety. Overall, the results support the value of evaluating trajectory predictors with both displacement accuracy and collision-risk metrics.

\bibliographystyle{{ieeetr}}
\bibliography{{references}}
\end{{document}}
"""
    (REPORT / "main.tex").write_text(textwrap.dedent(main).strip() + "\n", encoding="utf-8")


def write_summary(data) -> None:
    dw = data["dw_summary"].copy()
    global_summary = data["global_summary"].copy()
    colab_k100 = summarize_colab_k100(data["colab_k100_raw"])
    lines = [
        "# Final Report Asset Summary",
        "",
        "Generated assets for `reports/independent_report/main.tex`.",
        "",
        "## Input Validation",
        "- Proposal PDF, TA feedback, project description PDF: found.",
        f"- Dataset-wise method summary rows: {len(dw)}.",
        f"- Dataset-wise selected model rows: {len(data['dw_models'])}.",
        f"- Local global summary rows: {len(global_summary)}.",
        f"- Colab K100 methods: {len(colab_k100)}.",
        "",
        "## Main Claims",
    ]
    for method in ["ecp", "hinge", "analytic", "gauss", "ttc"]:
        r = dw.loc[dw["Method"] == method].iloc[0]
        lines.append(
            f"- {method}: ADE ratio {r['ADE_ratio']:.3f}, FDE ratio {r['FDE_ratio']:.3f}, "
            f"ColRate reduction {r['ColRate_reduction_pct']:.2f}%, "
            f"MeanPen reduction {r['Penetration_reduction_pct']:.2f}%, "
            f"MinDist-p10 improvement {r['MinDist_p10_improvement_pct']:.2f}%."
        )
    lines.extend(
        [
            "",
            "## Generated Tables",
            "- `tables/loss_design_table.tex`",
            "- `tables/main_datasetwise_table.tex`",
            "- `tables/global_vs_datasetwise_table.tex`",
            "- `tables/colab_k100_table.tex`",
            "- `tables/per_dataset_best_table.tex`",
            "",
            "## Generated Figures",
            "- `figures/method_overview.png`",
            "- `figures/accuracy_safety_tradeoff.png`",
            "- `figures/collision_metric_bars.png`",
            "- `figures/colrate_by_dataset_clean.png`",
            "- `figures/mindist_p10_by_dataset_clean.png`",
            "- `figures/dataset_method_colrate_heatmap.png`",
            "- `figures/datasetwise_selection_sources.png`",
            "- `figures/k20_k100_colrate_sensitivity.png`",
            "- `figures/trajectory_case_1_hotel_ecp.png`",
            "- `figures/trajectory_case_2_zara2_hinge.png`",
            "- `figures/trajectory_case_3_hotel_gauss.png`",
        ]
    )
    (REPORT / "report_assets_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    data = load_inputs()
    make_tables(data)
    make_method_overview()
    make_summary_figures(data)
    make_trajectory_cases(data)
    write_bib()
    write_main_tex(data)
    write_summary(data)
    print(f"Wrote report assets to {REPORT}")
    print(f"Main LaTeX: {REPORT / 'main.tex'}")
    print(f"Summary: {REPORT / 'report_assets_summary.md'}")


if __name__ == "__main__":
    main()
