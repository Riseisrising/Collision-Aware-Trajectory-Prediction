# Collision-Aware Trajectory Prediction

Collision-aware extensions for Social-STGCNN on ETH/UCY pedestrian trajectory prediction. The project adds auxiliary collision-risk losses, evaluates accuracy and safety metrics, and keeps the final CS 7643 report assets for audit and reproduction.

## Repository Layout

```text
.
|-- src/collision_aware_trajectory_prediction/   # Model, metrics, dataset loader, collision losses
|-- scripts/                                     # Training, evaluation, experiment, and report scripts
|   `-- reporting/                               # Table and figure generation helpers
|-- notebooks/                                   # Colab experiment notebooks
|-- data/datasets/                               # ETH/UCY train/val/test splits
|-- experiments/                                 # Checkpoints, logs, result CSVs, figures, completion flags
|-- reports/                                     # Group and independent LaTeX/PDF reports
|-- docs/                                        # Planning notes and package manifests
|-- external_inputs/                             # Proposal, feedback, worksheet, and Colab archive inputs
|-- team_contributions/                          # Preserved teammate project packages
|   `-- social_stgcnn_member/                    # Imported Social-STGCNN baseline/collision package
|-- requirements.txt
|-- pyproject.toml
`-- LICENSE
```

## Setup

Run commands from the repository root.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip install -e .
```

The editable install exposes the package under `src/`, so scripts can import:

```python
collision_aware_trajectory_prediction
```

## Main Commands

Train one model:

```bash
python scripts/train.py --dataset eth --tag demo-eth --collision_loss hinge --lambda_col 0.1 --d_min 0.2 --use_lrschd
```

Evaluate checkpoints:

```bash
python scripts/eval_all.py --pattern "experiments/checkpoint/*" --output "experiments/results/eval_all_results.csv"
```

Run the local CUDA K=20 experiment protocol:

```bash
python scripts/run_local_cuda_40_k20.py --smoke-only
python scripts/run_local_cuda_40_k20.py
```

Run the dataset-wise tuning protocol:

```bash
python scripts/run_local_datasetwise_tuning_k20.py --smoke-only
python scripts/run_local_datasetwise_tuning_k20.py
```

## Key Artifacts

- `experiments/results/stageD_final_test_k20_with_methods.csv`: global UNIV-tuned full-run test results.
- `experiments/results/datasetwise_final_test_with_methods_k20.csv`: dataset-wise selected full-run test results.
- `experiments/results/datasetwise_method_summary_k20.csv`: compact method-level summary.
- `experiments/checkpoint/`: retained model checkpoints.
- `reports/group_latest_latex/egpaper_for_review.pdf`: latest group report PDF.
- `reports/group_latest_latex/egpaper_for_review.tex`: latest group report LaTeX source.
- `team_contributions/social_stgcnn_member/`: teammate's original Social-STGCNN code, baseline experiments, notebooks, datasets, checkpoints, and plots imported from `DLproject-Social-STGCNN-Trajectory-Prediction.zip`.

## Notes

The original handoff zip mixed source code, generated outputs, reports, and external inputs. This GitHub-ready version keeps those artifacts, but moves runnable code into a standard `src/` plus `scripts/` layout. Runtime outputs still live under `experiments/`, and data remains under `data/datasets/`.

The teammate contribution is kept in `team_contributions/social_stgcnn_member/` as a preserved package rather than merged into the refactored `src/` tree. That keeps the final repository reproducible while making ownership and experiment provenance clear.
