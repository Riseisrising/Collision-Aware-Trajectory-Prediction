"""Lightweight monitor for the dataset-wise tuning background runner."""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

from collision_aware_trajectory_prediction.paths import CHECKPOINT_DIR, COMPLETE_FLAGS_DIR, LOGS_DIR


ERROR_PATTERN = re.compile(r"Traceback|RuntimeError|CUDA out of memory|FileNotFoundError|KeyError|failed ret", re.I)
EPOCH_PATTERN = re.compile(r" : (\d+)\s*$", re.M)


def process_alive(pid: int) -> bool:
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"Get-Process -Id {pid} -ErrorAction SilentlyContinue"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return completed.returncode == 0


def latest_epoch(path: Path):
    if not path.exists():
        return None
    text = path.read_text(errors="ignore")
    epochs = [int(match.group(1)) for match in EPOCH_PATTERN.finditer(text)]
    return max(epochs) if epochs else None


def build_status(pid: int, err_log: Path) -> str:
    alive = process_alive(pid)
    flags = len(list(COMPLETE_FLAGS_DIR.glob("dwF-*.done")))
    ckpts = len([p for p in CHECKPOINT_DIR.glob("dwF-*") if (p / "val_best.pth").exists()])
    err_hits = 0
    if err_log.exists():
        err_hits = len(ERROR_PATTERN.findall(err_log.read_text(errors="ignore")))

    lines = [
        time.strftime("%Y-%m-%d %H:%M:%S"),
        f"runner_alive={alive}",
        f"dwF_flags={flags}",
        f"dwF_checkpoints={ckpts}",
        f"error_hits={err_hits}",
    ]
    for log in sorted(LOGS_DIR.glob("dwF-*.out.log")):
        epoch = latest_epoch(log)
        if epoch is not None:
            lines.append(f"{log.name[:-8]} epoch={epoch}/250")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--err-log", default=str(LOGS_DIR / "datasetwise_tuning_resume_20260501_132517.err.log"))
    parser.add_argument("--latest", default=str(LOGS_DIR / "datasetwise_monitor_latest.txt"))
    parser.add_argument("--history", default=str(LOGS_DIR / "datasetwise_monitor_history.log"))
    args = parser.parse_args()

    latest = Path(args.latest)
    history = Path(args.history)
    err_log = Path(args.err_log)
    latest.parent.mkdir(parents=True, exist_ok=True)

    while True:
        status = build_status(args.pid, err_log)
        latest.write_text(status + "\n", encoding="utf-8")
        with history.open("a", encoding="utf-8") as handle:
            handle.write(status + "\n---\n")
        if f"runner_alive=False" in status:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
