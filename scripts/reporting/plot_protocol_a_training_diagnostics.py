import os
import pickle
from pathlib import Path

from collision_aware_trajectory_prediction.paths import CHECKPOINT_DIR, MPLCONFIG_DIR, REPORTS_DIR, RESULTS_DIR

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_CSV = RESULTS_DIR / "stageD_final_test_k20_with_methods.csv"
OUT_DIR = REPORTS_DIR / "group_latest_latex"

RELATIVE_PNG = OUT_DIR / "protocol_a_relative_training_loss_curves.png"
RELATIVE_PDF = OUT_DIR / "protocol_a_relative_training_loss_curves.pdf"
HEATMAP_PNG = OUT_DIR / "protocol_a_post_scheduler_loss_heatmap.png"
HEATMAP_PDF = OUT_DIR / "protocol_a_post_scheduler_loss_heatmap.pdf"
AUDIT_CSV = OUT_DIR / "protocol_a_training_diagnostics_audit.csv"

DATASET_ORDER = ["eth", "hotel", "univ", "zara1", "zara2"]
DATASET_LABEL = {
    "eth": "ETH",
    "hotel": "HOTEL",
    "univ": "UNIV",
    "zara1": "ZARA1",
    "zara2": "ZARA2",
}
METHOD_ORDER = [
    "hinge",
    "exp",
    "inv",
    "gauss",
    "ecp",
    "analytic",
    "ttc",
    "social_mask",
]
METHOD_LABEL = {
    "hinge": "hinge",
    "exp": "exp",
    "inv": "inv",
    "gauss": "gauss",
    "ecp": "ecp",
    "analytic": "analytic",
    "ttc": "ttc",
    "social_mask": "social-mask",
}
COLORS = {
    "hinge": "#1f77b4",
    "exp": "#ff7f0e",
    "inv": "#9467bd",
    "gauss": "#8c564b",
    "ecp": "#d62728",
    "analytic": "#2ca02c",
    "ttc": "#17becf",
    "social_mask": "#bcbd22",
}


def load_curves():
    df = pd.read_csv(RESULTS_CSV)
    curves = {}
    audit_rows = []
    for _, row in df.iterrows():
        dataset = str(row["Dataset"]).lower()
        method = str(row["Method"]).lower()
        tag = str(row["tag"])
        if dataset not in DATASET_ORDER or method not in METHOD_ORDER + ["baseline"]:
            continue
        metrics_path = CHECKPOINT_DIR / tag / "metrics.pkl"
        with metrics_path.open("rb") as f:
            metrics = pickle.load(f)
        train_loss = np.asarray(metrics["train_loss"], dtype=float)
        curves[(dataset, method)] = train_loss
        post_scheduler = train_loss[150:] if len(train_loss) > 150 else train_loss
        audit_rows.append(
            {
                "Dataset": dataset,
                "Method": method,
                "tag": tag,
                "epochs": len(train_loss),
                "initial_train_loss": train_loss[0],
                "final_train_loss": train_loss[-1],
                "post_scheduler_mean_train_loss": float(np.mean(post_scheduler)),
            }
        )
    return curves, pd.DataFrame(audit_rows)


def plot_relative_curves(curves):
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.0), dpi=220, sharex=True)
    axes = axes.ravel()

    all_deltas = []
    for dataset in DATASET_ORDER:
        baseline = curves[(dataset, "baseline")]
        for method in METHOD_ORDER:
            all_deltas.append(curves[(dataset, method)] - baseline)
    all_deltas = np.concatenate(all_deltas)
    y_lim = max(0.0012, float(np.nanpercentile(np.abs(all_deltas), 99)) * 1.1)

    for ax, dataset in zip(axes, DATASET_ORDER):
        baseline = curves[(dataset, "baseline")]
        x = np.arange(1, len(baseline) + 1)
        for method in METHOD_ORDER:
            delta = curves[(dataset, method)] - baseline
            ax.plot(
                x,
                delta * 1000.0,
                color=COLORS[method],
                linewidth=1.35 if method != "inv" else 1.9,
                alpha=0.90,
                label=METHOD_LABEL[method],
            )
        ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.axvline(150, color="#999999", linewidth=0.8, linestyle=":", alpha=0.75)
        ax.set_title(DATASET_LABEL[dataset], fontsize=11, pad=5)
        ax.grid(True, axis="y", color="#e5e5e5", linewidth=0.7)
        ax.set_ylim(-y_lim * 1000.0, y_lim * 1000.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].axis("off")
    handles = []
    labels = []
    for method in METHOD_ORDER:
        handle, = axes[-1].plot([], [], color=COLORS[method], linewidth=2.0, label=METHOD_LABEL[method])
        handles.append(handle)
        labels.append(METHOD_LABEL[method])

    fig.suptitle("Protocol A training loss relative to baseline", fontsize=16, y=0.98)
    fig.text(
        0.5,
        0.925,
        r"Each curve is $(L_{\mathrm{method}} - L_{\mathrm{baseline}}) \times 10^3$; dotted line marks the LR scheduler step.",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    fig.supxlabel("Epoch", fontsize=12, y=0.06)
    fig.supylabel(r"Training-loss difference ($\times 10^3$)", fontsize=12, x=0.04)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        fontsize=10,
    )
    fig.tight_layout(rect=(0.055, 0.09, 0.995, 0.925))
    fig.savefig(RELATIVE_PNG, bbox_inches="tight")
    fig.savefig(RELATIVE_PDF, bbox_inches="tight")
    plt.close(fig)


def plot_post_scheduler_heatmap(audit_df):
    mean_lookup = {
        (row["Dataset"], row["Method"]): row["post_scheduler_mean_train_loss"]
        for _, row in audit_df.iterrows()
    }
    matrix = []
    for dataset in DATASET_ORDER:
        baseline_mean = mean_lookup[(dataset, "baseline")]
        matrix.append(
            [
                (mean_lookup[(dataset, method)] - baseline_mean) * 1000.0
                for method in METHOD_ORDER
            ]
        )
    matrix = np.asarray(matrix, dtype=float)

    vmax = max(0.25, float(np.nanmax(np.abs(matrix))) * 1.05)
    fig, ax = plt.subplots(figsize=(9.6, 3.8), dpi=220)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(METHOD_ORDER)))
    ax.set_xticklabels([METHOD_LABEL[m] for m in METHOD_ORDER], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(np.arange(len(DATASET_ORDER)))
    ax.set_yticklabels([DATASET_LABEL[d] for d in DATASET_ORDER], fontsize=10)
    ax.set_title("Post-scheduler mean training loss relative to baseline", fontsize=14, pad=10)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            color = "white" if abs(value) > vmax * 0.55 else "#222222"
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=8.5, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label(r"Mean loss difference, epochs 151-250 ($\times 10^3$)", fontsize=9)
    ax.set_xlabel("Collision-aware loss", fontsize=11)
    ax.set_ylabel("Scene", fontsize=11)
    fig.tight_layout()
    fig.savefig(HEATMAP_PNG, bbox_inches="tight")
    fig.savefig(HEATMAP_PDF, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    curves, audit_df = load_curves()

    for dataset in DATASET_ORDER:
        missing = [method for method in METHOD_ORDER + ["baseline"] if (dataset, method) not in curves]
        if missing:
            raise RuntimeError(f"Missing curves for {dataset}: {missing}")

    plot_relative_curves(curves)
    audit_df.to_csv(AUDIT_CSV, index=False)
    plot_post_scheduler_heatmap(audit_df)
    print(f"wrote {RELATIVE_PNG}")
    print(f"wrote {HEATMAP_PNG}")
    print(f"wrote {AUDIT_CSV}")


if __name__ == "__main__":
    main()
