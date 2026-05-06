# Local CUDA 40-run K20 Health Check

Checked on 2026-04-30.

## Environment

- PyTorch: 2.10.0+cu130
- CUDA available: True
- GPU: NVIDIA GeForce RTX 5070 Ti
- Main runner: `run_local_cuda_40_k20.py`
- Main command: `python run_local_cuda_40_k20.py --max_parallel 3 --threads_per_run 2`

## Completion

| Stage | Expected | Done flags | Checkpoints | Status |
|---|---:|---:|---:|---|
| Smoke | 1 | 1 | 1 | complete |
| Stage A baseline | 5 | 5 | 5 | complete |
| Stage B UNIV tuning | 40 | 40 | 40 | complete |
| Stage D final | 40 | 40 | 40 | complete |

Total full experiment training runs: 85, plus 1 smoke run.

## Key Outputs

| File | Rows | Purpose |
|---|---:|---|
| `results/local_cuda_smoke_val_k2.csv` | 1 | CUDA smoke validation |
| `results/stageA_baseline_val_k20.csv` | 5 | baseline validation by scene |
| `results/stageA_baseline_test_k20.csv` | 5 | baseline test by scene |
| `results/stageB_univ40_val_k20.csv` | 40 | UNIV compact tuning grid |
| `results/stageC_selected_one_per_loss_40run.csv` | 8 | selected config per collision loss |
| `results/stageD_final_test_k20.csv` | 45 | final K=20 test metrics |
| `results/stageD_final_test_k20_with_methods.csv` | 45 | final test metrics with method labels |
| `results/stageD_final_vs_baseline_k20.csv` | 45 | per-scene relative-to-baseline comparison |
| `results/report_method_summary_k20.csv` | 9 | absolute method summary |
| `results/report_vs_baseline_summary_k20.csv` | 9 | relative method summary |
| `results/report_summary.md` | 1 | markdown report summary |

Figures:

- `figures/ade_vs_mean_penetration_k20.png`
- `figures/colrate_by_dataset_k20.png`
- `figures/mindist_p10_by_dataset_k20.png`

## Selected UNIV Configs

| Loss | lambda_col | d_min | ADE ratio | FDE ratio | Accuracy tradeoff |
|---|---:|---:|---:|---:|---|
| hinge | 0.30 | 0.2 | 0.9976 | 0.9922 | False |
| exp | 0.30 | 0.2 | 0.9908 | 0.9854 | False |
| inv | 0.30 | 0.2 | 0.9893 | 0.9825 | False |
| gauss | 0.10 | 0.3 | 0.9995 | 1.0013 | False |
| ecp | 0.10 | 0.2 | 0.9995 | 0.9929 | False |
| analytic | 0.03 | 0.2 | 0.9920 | 0.9857 | False |
| ttc | 0.03 | 0.2 | 0.9943 | 0.9849 | False |
| social_mask | 0.10 | 0.2 | 0.9951 | 0.9843 | False |

## Final Method Summary

| Method | ADE | FDE | ColRate_avg | MeanPenetration | MinDist_p10 |
|---|---:|---:|---:|---:|---:|
| social_mask | 0.462235 | 0.824280 | 0.331133 | 0.020916 | 0.526640 |
| exp | 0.463883 | 0.823670 | 0.327467 | 0.020706 | 0.527975 |
| inv | 0.469703 | 0.848350 | 0.328001 | 0.020724 | 0.529707 |
| ttc | 0.470545 | 0.831626 | 0.330801 | 0.021088 | 0.525647 |
| analytic | 0.472880 | 0.850813 | 0.324037 | 0.020545 | 0.533709 |
| ecp | 0.474291 | 0.854766 | 0.323276 | 0.020624 | 0.526770 |
| hinge | 0.478207 | 0.860564 | 0.320084 | 0.020237 | 0.538326 |
| baseline | 0.478358 | 0.854487 | 0.331090 | 0.021037 | 0.516354 |
| gauss | 0.479107 | 0.867431 | 0.325645 | 0.020737 | 0.533749 |

## Relative To Baseline

| Method | ADE ratio | FDE ratio | ColRate reduction % | Penetration reduction % | MinDist p10 improvement % |
|---|---:|---:|---:|---:|---:|
| social_mask | 0.968188 | 0.962267 | 1.703316 | 3.436165 | 1.568988 |
| exp | 0.972987 | 0.963509 | 2.337292 | 2.772784 | 1.251123 |
| inv | 0.979506 | 0.978808 | 2.198986 | 2.711385 | 2.110834 |
| analytic | 0.983782 | 0.980446 | 7.325113 | 6.934537 | 2.432879 |
| ecp | 0.991196 | 0.992718 | 7.176331 | 5.916238 | 1.517950 |
| gauss | 0.995115 | 0.997976 | 7.024050 | 6.514112 | 2.545630 |
| hinge | 0.997405 | 0.997524 | 7.865342 | 8.063547 | 3.125218 |
| baseline | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| ttc | 0.985442 | 0.972553 | -1.696013 | -1.100454 | -0.569058 |

## Notes

- All selected loss configs satisfy the Stage C non-inferiority rule on UNIV validation with no accuracy tradeoff flag.
- On the five-scene K=20 final test, `hinge`, `analytic`, `ecp`, and `gauss` show the clearest collision-risk reduction while keeping ADE/FDE within roughly 1 percent of the same-run baseline.
- `social_mask`, `exp`, and `inv` improve ADE/FDE more strongly, but their collision-risk improvement is smaller.
- `ttc` improves ADE/FDE but is worse than baseline on the aggregate collision-risk metrics in this run.
