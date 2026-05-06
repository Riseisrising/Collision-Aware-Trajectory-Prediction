import re
import os
from pathlib import Path

from collision_aware_trajectory_prediction.paths import LOGS_DIR, MPLCONFIG_DIR, REPORTS_DIR

LOG_DIR = LOGS_DIR
FIG_DIR = REPORTS_DIR / "independent_report" / "figures"
MPL_DIR = MPLCONFIG_DIR
MPL_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib.pyplot as plt


RUNS = {
    "Baseline": "localA-eth-none-lam0p0-d0p2-seed0.out.log",
    "ECP": "localD-eth-ecp-lam0p1-d0p2-ecp_k10p0-seed0.out.log",
    "Hinge": "localD-eth-hinge-lam0p3-d0p2-seed0.out.log",
    "TTC": "localD-eth-ttc-lam0p03-d0p2-ttc_threshold2p0-ttc_beta5p0-seed0.out.log",
}


def parse_epoch_losses(path: Path):
    train = {}
    val = {}
    current_epoch = None
    for line in path.read_text(errors="ignore").splitlines():
        match = re.search(r"Epoch:\s+.*?:\s+(\d+)", line)
        if match:
            current_epoch = int(match.group(1))
            continue
        if current_epoch is None:
            continue
        match = re.search(r"train_loss\s+([-+0-9.eE]+)", line)
        if match:
            train[current_epoch] = float(match.group(1))
            continue
        match = re.search(r"val_loss\s+([-+0-9.eE]+)", line)
        if match:
            val[current_epoch] = float(match.group(1))
    epochs = sorted(set(train) & set(val))
    return epochs, [train[e] for e in epochs], [val[e] for e in epochs]


def make_training_curve():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    for label, filename in RUNS.items():
        path = LOG_DIR / filename
        if not path.exists():
            continue
        epochs, train, val = parse_epoch_losses(path)
        if not epochs:
            continue
        axes[0].plot(epochs, train, label=label, linewidth=1.5)
        axes[1].plot(epochs, val, label=label, linewidth=1.5)

    for ax, title in zip(axes, ["Training loss", "Validation loss"]):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("NLL + collision loss")
        ax.grid(True, alpha=0.25)
        ax.axvline(150, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(153, ax.get_ylim()[1] * 0.88, "LR step", fontsize=8, color="gray")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves_eth_appendix.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    make_training_curve()
