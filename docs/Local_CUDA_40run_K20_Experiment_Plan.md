# Local CUDA 40-run K20 Experiment Plan

Updated: 2026-04-30  
Status: Completed locally with `run_local_cuda_40_k20.py`

## Summary

This local experiment uses CUDA PyTorch on the RTX 5070 Ti:

```text
torch = 2.10.0+cu130
torch.cuda.is_available() = True
GPU = NVIDIA GeForce RTX 5070 Ti
GPU VRAM = 16 GB
CPU logical processors = 16
```

It keeps the compact 40-run UNIV tuning grid and evaluates only `K=20`. `K=100` is intentionally skipped and should be described as a future robustness check.

Recommended initial parallelism:

```text
MAX_PARALLEL = 3
THREADS_PER_RUN = 2
```

If stable for 20-30 minutes, try:

```text
MAX_PARALLEL = 4
THREADS_PER_RUN = 2
```

Do not start with `MAX_PARALLEL >= 5` on local Windows WDDM + 16 GB VRAM.

## Fixed Training Configuration

All baseline and collision-aware models use the same paper-aligned Social-STGCNN setup:

```text
obs_seq_len = 8
pred_seq_len = 12
batch_size = 128
num_epochs = 250
optimizer = SGD
lr = 0.01
use_lrschd = true
lr_sh_rate = 150
lr scheduler gamma = 0.2
n_stgcnn = 1
n_txpcnn = 5
kernel_size = 3
seed = 0
```

The graph adjacency kernel remains the Social-STGCNN paper/official implementation:

```text
A_ij = 1 / ||v_i - v_j||_2, if distance != 0
A_ij = 0, otherwise
```

## Stages

### Stage 0: Smoke Test

- Train `univ` baseline for 2 epochs.
- Evaluate validation split with `K=2`.
- Verify CUDA availability, checkpoint creation, metrics output, and completion flag behavior.

### Stage A: Baseline

- Train baseline models on `eth`, `hotel`, `univ`, `zara1`, and `zara2`.
- Evaluate validation and test with `K=20`.

### Stage B: 40-run UNIV Compact Tuning

All eight losses are tuned on `univ` only.

Each loss uses the same five `(lambda_col, d_min)` configs:

```text
(0.03, 0.2)
(0.1,  0.2)
(0.3,  0.2)
(0.1,  0.3)
(0.3,  0.3)
```

Loss-specific defaults:

```text
ecp_k = 10
analytic_beta = 10
ttc_threshold = 2.0
ttc_beta = 5.0
social_mask: d_group = 0.5, mask_weight = 0.1, base_loss = hinge
```

### Stage C: Selection

- Select one configuration per loss.
- Prefer `ADE/FDE <= 1.05 * baseline`.
- Relax to `1.10` if needed and mark `accuracy_tradeoff=True`.

### Stage D: Final Five-Scene Training

- Train 8 selected losses on 5 scenes, producing 40 final collision-aware runs.
- Reuse Stage A baselines.
- Evaluate final test metrics with `K=20` only.

## Outputs

```text
results/stageA_baseline_val_k20.csv
results/stageA_baseline_test_k20.csv
results/stageB_univ40_manifest.csv
results/stageB_univ40_val_k20.csv
results/stageB_univ40_val_with_baseline_ratios.csv
results/stageC_selected_one_per_loss_40run.csv
results/stageD_manifest.csv
results/stageD_final_test_k20.csv
results/stageD_final_test_k20_with_methods.csv
results/stageD_final_vs_baseline_k20.csv
results/report_method_summary_k20.csv
results/report_vs_baseline_summary_k20.csv
results/report_summary.md
results/local_cuda_40_k20_healthcheck.md
figures/ade_vs_mean_penetration_k20.png
figures/colrate_by_dataset_k20.png
figures/mindist_p10_by_dataset_k20.png
```

Final completion check:

```text
localSmoke: 1/1 done flags and checkpoints
localA baseline: 5/5 done flags and checkpoints
localB UNIV tuning: 40/40 done flags and checkpoints
localD final: 40/40 done flags and checkpoints
```

## Resume Rules

- If `complete_flags/<tag>.done` and `checkpoint/<tag>/val_best.pth` both exist, skip that run.
- If checkpoint exists but `.done` is missing, treat the run as incomplete and retrain it.
- Evaluation CSVs are reused only when they already cover all expected checkpoint runs.

## Runtime Estimate

```text
3 x 2 parallelism: 6-10 hours
4 x 2 parallelism: 4.5-8 hours
conservative upper bound: 10-12 hours
```

If CUDA OOM or process instability occurs, reduce to:

```text
MAX_PARALLEL = 2
THREADS_PER_RUN = 2
```
