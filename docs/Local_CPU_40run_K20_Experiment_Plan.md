# Local CPU 40-run K20 Experiment Plan

Updated: 2026-04-29  
Status: Saved for local execution planning

## Summary

This is a local CPU-friendly version of the collision-aware Social-STGCNN experiment.

It uses a compact 40-run UNIV hyperparameter tuning grid and evaluates only `K=20`. It skips the `K=100` robustness evaluation to keep local runtime practical.

The current local environment should be treated as CPU-only:

```text
torch.cuda.is_available() = False
CPU logical processors = 16
```

Recommended local parallelism:

```text
MAX_PARALLEL = 4
THREADS_PER_RUN = 4
```

If the machine becomes too sluggish, reduce to:

```text
MAX_PARALLEL = 3
THREADS_PER_RUN = 4
```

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

The adjacency matrix is then converted to a normalized Laplacian.

## Stage Design

### Stage 0: Smoke Test

- Train a tiny `univ` baseline for 2 epochs.
- Evaluate with `K=2`.
- Verify dataset loading, checkpoint writing, metrics output, and completion flag behavior.

### Stage A: Self-Trained Baseline

Train baseline models on all five scenes:

```text
eth
hotel
univ
zara1
zara2
```

Baseline settings:

```text
collision_loss = none
lambda_col = 0
```

Outputs:

```text
results/stageA_baseline_val_k20.csv
results/stageA_baseline_test_k20.csv
```

### Stage B: 40-run UNIV Compact Tuning

All eight collision-aware losses are tuned only on `univ`.

Each loss uses the same five core `(lambda_col, d_min)` configurations:

```text
(0.03, 0.2)
(0.1,  0.2)
(0.3,  0.2)
(0.1,  0.3)
(0.3,  0.3)
```

Loss-specific hyperparameters are fixed:

```text
ecp:
  ecp_k = 10

analytic:
  analytic_beta = 10

ttc:
  ttc_threshold = 2.0
  ttc_beta = 5.0

social_mask:
  d_group = 0.5
  mask_weight = 0.1
  base_loss = hinge
```

Total Stage B runs:

```text
8 losses * 5 configs = 40 runs
```

Outputs:

```text
results/stageB_univ40_manifest.csv
results/stageB_univ40_val_k20.csv
results/stageB_univ40_val_with_baseline_ratios.csv
```

### Stage C: Select One Config Per Loss

Selection rule:

1. Compare every config against the self-trained `univ` baseline.
2. Prefer configs satisfying:

```text
ADE <= 1.05 * baseline_ADE
FDE <= 1.05 * baseline_FDE
```

3. Among valid configs, select the lowest collision composite score:

```text
score =
  0.45 * normalized ColRate_avg
+ 0.30 * normalized MeanPenetration
+ 0.15 * normalized ExcessColRate
+ 0.10 * normalized NearColRate
```

4. If a loss has no config within the 1.05 accuracy threshold, relax to 1.10 and mark it as `accuracy_tradeoff=True`.
5. Select exactly one configuration per loss.

Output:

```text
results/stageC_selected_one_per_loss_40run.csv
```

### Stage D: Final Five-Scene Training

Train the eight selected loss configurations on all five scenes:

```text
8 selected losses * 5 scenes = 40 final runs
```

Baseline checkpoints are reused from Stage A.

Only `K=20` test evaluation is run.

Outputs:

```text
results/stageD_final_test_k20.csv
results/stageD_final_test_k20_with_methods.csv
results/report_method_summary_k20.csv
figures/ade_vs_mean_penetration_k20.png
figures/colrate_by_dataset_k20.png
figures/mindist_p10_by_dataset_k20.png
results/report_summary.md
```

## Metrics

The local experiment keeps the same main accuracy and collision-risk metrics:

```text
ADE
FDE
ColRate_avg
MeanPenetration
MaxPenetration
MeanColFrames_pct
NearColRate
MinDist_mean / median / p5 / p10 / p25
MinTTC
MeanTTC
ColProb_avg
ColProb_max
GT_* metrics
ExcessColRate = Pred ColRate_avg - GT ColRate_avg
ExcessPenetration = Pred MeanPenetration - GT MeanPenetration
```

`K=100` is not run in this local version. The report should describe it as a future robustness check.

## Resume Strategy

Local resume rules:

- If `complete_flags/<tag>.done` and `checkpoint/<tag>/val_best.pth` both exist, skip that run.
- If checkpoint exists but the `.done` flag is missing, treat the run as incomplete and retrain it.
- Evaluation should skip completed CSV outputs only when all expected runs are already covered.
- Otherwise, evaluate only missing checkpoints and append/update the result CSV.

## Runtime Estimate

Training workload:

```text
Stage A: 5 runs
Stage B: 40 runs
Stage D: 40 runs
Total:   85 full 250-epoch runs
```

Based on previous local logs:

```text
median time per 250-epoch run ~= 22 minutes
```

With:

```text
MAX_PARALLEL = 4
THREADS_PER_RUN = 4
```

Estimated time:

```text
training:     7.5-10 hours
K=20 eval:    1-3 hours
total:        9-14 hours
conservative: up to 16 hours
```

If using:

```text
MAX_PARALLEL = 3
THREADS_PER_RUN = 4
```

Estimated total:

```text
12-18 hours
```

## Acceptance Criteria

- Smoke test passes.
- Stage A produces five baseline models and K=20 val/test metrics.
- Stage B trains and evaluates 40 UNIV tuning runs.
- Stage C selects one config per loss.
- Stage D trains 40 final collision-aware models and evaluates K=20 test metrics.
- Final report artifacts are generated under `results/` and `figures/`.
