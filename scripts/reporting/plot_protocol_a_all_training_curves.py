import os
import pickle
from pathlib import Path

from collision_aware_trajectory_prediction.paths import CHECKPOINT_DIR, MPLCONFIG_DIR, REPORTS_DIR, RESULTS_DIR

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GROUP_REPORT_DIR = REPORTS_DIR / "group_latest_latex"
RESULTS_CSV = RESULTS_DIR / "stageD_final_test_k20_with_methods.csv"
OUTPUT_PNG = GROUP_REPORT_DIR / "protocol_a_all_training_loss_curves.png"
OUTPUT_PDF = GROUP_REPORT_DIR / "protocol_a_all_training_loss_curves.pdf"
AUDIT_CSV = GROUP_REPORT_DIR / "protocol_a_all_training_loss_curves_audit.csv"

DATASET_ORDER = ["eth", "hotel", "univ", "zara1", "zara2"]
DATASET_LABEL = {
    "eth": "ETH",
    "hotel": "HOTEL",
    "univ": "UNIV",
    "zara1": "ZARA1",
    "zara2": "ZARA2",
}
METHOD_ORDER = [
    "baseline",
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
    "baseline": "baseline",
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
    "baseline": "#222222",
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
    curves = []
    audit_rows = []
    for _, row in df.iterrows():
        dataset = str(row["Dataset"]).lower()
        method = str(row["Method"]).lower()
        tag = str(row["tag"])
        metrics_path = CHECKPOINT_DIR / tag / "metrics.pkl"
        if dataset not in DATASET_ORDER or method not in METHOD_ORDER:
            continue
        with metrics_path.open("rb") as f:
            metrics = pickle.load(f)
        train_loss = np.asarray(metrics["train_loss"], dtype=float)
        curves.append(
            {
                "dataset": dataset,
                "method": method,
                "tag": tag,
                "train_loss": train_loss,
            }
        )
        audit_rows.append(
            {
                "Dataset": dataset,
                "Method": method,
                "tag": tag,
                "epochs": len(train_loss),
                "initial_train_loss": train_loss[0],
                "final_train_loss": train_loss[-1],
                "min_train_loss": np.nanmin(train_loss),
                "max_train_loss": np.nanmax(train_loss),
            }
        )
    pd.DataFrame(audit_rows).to_csv(AUDIT_CSV, index=False)
    return curves


def plot(curves):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), dpi=220, sharex=True, sharey=True)
    axes = axes.ravel()

    y_min = min(float(np.nanmin(c["train_loss"])) for c in curves)
    y_max = max(float(np.nanmax(c["train_loss"])) for c in curves)
    pad = (y_max - y_min) * 0.08

    for ax, dataset in zip(axes, DATASET_ORDER):
        subset = [c for c in curves if c["dataset"] == dataset]
        for method in METHOD_ORDER:
            method_curves = [c for c in subset if c["method"] == method]
            for curve in method_curves:
                y = curve["train_loss"]
                x = np.arange(1, len(y) + 1)
                ax.plot(
                    x,
                    y,
                    color=COLORS[method],
                    linewidth=1.35 if method != "baseline" else 1.8,
                    alpha=0.86 if method != "baseline" else 0.95,
                    label=METHOD_LABEL[method],
                )
        ax.axhline(0.0, color="#aaaaaa", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.set_title(DATASET_LABEL[dataset], fontsize=11, pad=5)
        ax.grid(True, axis="y", color="#e4e4e4", linewidth=0.7)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].axis("off")
    handles = []
    labels = []
    for method in METHOD_ORDER:
        handle, = axes[-1].plot([], [], color=COLORS[method], linewidth=2.0, label=METHOD_LABEL[method])
        handles.append(handle)
        labels.append(METHOD_LABEL[method])

    fig.suptitle("Protocol A full-data training loss trajectories", fontsize=16, y=0.98)
    fig.supxlabel("Epoch", fontsize=12, y=0.06)
    fig.supylabel("Training loss", fontsize=12, x=0.04)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        fontsize=10,
    )
    fig.text(
        0.5,
        0.92,
        "Each panel shows 9 full 250-epoch runs: baseline plus 8 collision-aware losses.",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    fig.tight_layout(rect=(0.055, 0.085, 0.995, 0.93))

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close(fig)


def main():
    curves = load_curves()
    plot(curves)
    print(f"curves={len(curves)}")
    print(f"wrote {OUTPUT_PNG}")
    print(f"wrote {OUTPUT_PDF}")
    print(f"wrote {AUDIT_CSV}")


if __name__ == "__main__":
    main()
