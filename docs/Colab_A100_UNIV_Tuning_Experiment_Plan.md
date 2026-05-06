# Colab A100 UNIV Hyperparameter Tuning Experiment Plan

Updated: 2026-04-28  
Status: Saved for execution

## Summary

This plan updates the Colab experiment workflow for the collision-aware Social-STGCNN study.

The revised experiment removes all post-processing variants such as `pp_2x`, keeps all model training hyperparameters aligned with the Social-STGCNN paper and official training setup, tunes every collision-aware loss only on the `univ` dataset, and then evaluates the selected loss configurations on all five ETH/UCY scenes.

The Colab workflow must run code and datasets from local Colab storage under `/content` for speed, while periodically syncing checkpoints, logs, result CSVs, and completion flags to Google Drive for persistence and resume support.

## Fixed Training Configuration

All baseline and collision-aware models must use the same training setup:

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

The graph adjacency kernel remains the paper/official Social-STGCNN choice:

```text
A_ij = 1 / ||v_i - v_j||_2, if distance != 0
A_ij = 0, otherwise
```

The adjacency matrix is then converted to a normalized Laplacian as in the existing `utils.py` implementation.

This kernel is fixed for the main experiment so any differences can be attributed to the collision-aware loss rather than graph construction changes.

## Experiment Stages

### Stage 0: Smoke Test

- Train a tiny `univ` baseline for 2 epochs.
- Evaluate with `K=2`.
- Verify dataset loading, CUDA, checkpoint creation, metrics CSV output, Drive sync, and resume flag creation.
- No post-processing is used.

### Stage A: Self-Trained Baseline

- Train baseline models on all five datasets:
  - `eth`
  - `hotel`
  - `univ`
  - `zara1`
  - `zara2`
- Use `collision_loss=none` and `lambda_col=0`.
- Save validation and test metrics with `K=20`.

### Stage B: UNIV-Only Hyperparameter Tuning

All eight collision-aware losses are tuned only on `univ`.

Search space:

```text
hinge / exp / inv / gauss:
  lambda_col = [0.03, 0.1, 0.3]
  d_min = [0.2, 0.3]

ecp:
  lambda_col = [0.03, 0.1, 0.3]
  d_min = [0.2, 0.3]
  ecp_k = [5, 10]

analytic:
  lambda_col = [0.01, 0.03, 0.1]
  d_min = [0.2, 0.3]
  analytic_beta = [5, 10]

ttc:
  lambda_col = [0.03, 0.1, 0.3]
  d_min = [0.2, 0.3]
  ttc_threshold = [1.0, 2.0]
  ttc_beta = 5

social_mask:
  lambda_col = [0.03, 0.1, 0.3]
  d_min = [0.2, 0.3]
  d_group = [0.5]
  mask_weight = [0.0, 0.1]
  base_loss = hinge
```

Each Stage B model is trained for the full 250 epochs to keep the tuning comparison consistent with final training.

The reduced grid contains 72 UNIV runs:

```text
hinge / exp / inv / gauss: 24
ecp:                       12
analytic:                  12
ttc:                       12
social_mask:               12
total:                     72
```

### Stage C: Select One Config Per Loss

Selection rule:

1. Compare each config against the self-trained `univ` baseline.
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
5. Select exactly one tuned configuration per loss, for eight final loss configurations.

### Stage D: Final Five-Scene Training

- Train the eight selected loss configurations on all five datasets.
- This produces `8 * 5 = 40` collision-aware final runs.
- Reuse Stage A baseline checkpoints for comparison.
- Final evaluation uses:
  - `K=20` as the main result
  - `K=100` as a robustness check

## Metrics

The report focuses on accuracy and collision-risk metrics:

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

No post-processing metrics are part of this revised experiment.

## Colab Storage And Resume Strategy

Only the notebook should be updated. The existing uploaded project bundle or extracted project/data on Google Drive should be reused; datasets do not need to be uploaded again.

Runtime directory:

```text
/content/Collision-Aware-Trajectory-Prediction
```

Persistent Google Drive output directory:

```text
/content/drive/MyDrive/collision_colab_runs/univ_tuning_seed0
```

Startup behavior:

1. Mount Google Drive.
2. If `/content/Collision-Aware-Trajectory-Prediction/datasets` already exists, use it directly.
3. Else, if a Drive project directory with `datasets` exists, copy or sync it to `/content`.
4. Else, if a previously uploaded bundle zip exists on Drive, extract it to `/content`.
5. Do not require uploading a new dataset or project bundle.
6. Sync existing Drive outputs back to local runtime before launching new runs.

After each completed run, sync:

```text
checkpoint/<tag>/
logs/<tag>.out.log
logs/<tag>.err.log
results/
complete_flags/<tag>.done
```

Resume rule:

- If `complete_flags/<tag>.done` and `checkpoint/<tag>/val_best.pth` exist locally or in Drive, skip that run.
- If a checkpoint exists but the `.done` flag is missing, treat the run as incomplete and retrain it.
- Evaluation steps should skip completed CSV outputs only when the expected runs are already covered.

## Runtime Estimate

With A100 80GB, 12 CPU cores, 167 GB RAM, local `/content` data, and:

```text
MAX_PARALLEL = 10
THREADS_PER_RUN = 1
```

Estimated runtime:

```text
Stage 0 smoke:        2-6 minutes
Stage A baseline:     15-40 minutes
Stage B UNIV tuning:  2.5-6 hours
Stage C selection:    10-30 minutes
Stage D final runs:   1.5-4 hours
Final eval + plots:   1-3 hours
```

Expected total:

```text
5.5-13 hours
```

If GPU/RAM remains underused and logs update normally, increase to:

```text
MAX_PARALLEL = 12
THREADS_PER_RUN = 1
```

If Drive sync or process logs become unstable, reduce to:

```text
MAX_PARALLEL = 8
THREADS_PER_RUN = 1
```

## Acceptance Criteria

- The notebook runs without requiring a second dataset upload.
- Smoke test passes before full experiments.
- Stage B tunes all eight losses on `univ`.
- Stage C selects one final config per loss.
- Stage D produces five-scene K=20 and K=100 test results for baseline plus all eight selected losses.
- All results needed for the report are persisted to Google Drive and can survive Colab interruption.
