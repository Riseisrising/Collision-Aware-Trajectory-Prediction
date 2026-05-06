"""Repository-relative paths used by training and report scripts."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "data" / "datasets"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
CHECKPOINT_DIR = EXPERIMENTS_DIR / "checkpoint"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
LOGS_DIR = EXPERIMENTS_DIR / "logs"
FIGURES_DIR = EXPERIMENTS_DIR / "figures"
COMPLETE_FLAGS_DIR = EXPERIMENTS_DIR / "complete_flags"
MPLCONFIG_DIR = EXPERIMENTS_DIR / ".mplconfig"
REPORTS_DIR = REPO_ROOT / "reports"
EXTERNAL_INPUTS_DIR = REPO_ROOT / "external_inputs"


def ensure_experiment_dirs() -> None:
    for folder in [
        CHECKPOINT_DIR,
        LOGS_DIR,
        RESULTS_DIR,
        RESULTS_DIR / "per_scene",
        FIGURES_DIR,
        COMPLETE_FLAGS_DIR,
        MPLCONFIG_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)
