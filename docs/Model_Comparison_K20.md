# Model Comparison K20

本文件整理本地 CUDA 版 `40-run + K=20` 实验的模型对比。所有 final 模型均使用同一训练配置：250 epochs、SGD lr=0.01、StepLR `lr_sh_rate=150`、`n_stgcnn=1`、`n_txpcnn=5`、`kernel_size=3`、seed=0。所有 loss 的超参只在 UNIV validation 上调优，最终在 5 个 scene test split 上评估。

数据来源：

- `results/report_method_summary_k20.csv`
- `results/report_vs_baseline_summary_k20.csv`
- `results/stageC_selected_one_per_loss_40run.csv`
- `results/stageD_final_test_k20_with_methods.csv`

## Executive Summary

当前结果支持一个比较稳的结论：引入 collision-aware loss 后，可以在 ADE/FDE 不显著劣于同配置 baseline 的前提下，降低预测轨迹中的碰撞风险。最适合作为主结果展示的是 `hinge`、`analytic`、`ecp`、`gauss` 这一组；其中 `hinge` 的碰撞风险降低最明显。

`social_mask`、`exp`、`inv` 更偏向提升 ADE/FDE，碰撞改善较小，适合作为 accuracy-friendly 方法讨论。`ttc` 在这轮实验里虽然改善 ADE/FDE，但 aggregate collision metrics 变差，因此不建议作为当前主张的正例。

## Selected Configs

| Loss | lambda_col | d_min | Validation ADE ratio | Validation FDE ratio | Accuracy tradeoff |
|---|---:|---:|---:|---:|---|
| hinge | 0.30 | 0.2 | 0.9976 | 0.9922 | False |
| exp | 0.30 | 0.2 | 0.9908 | 0.9854 | False |
| inv | 0.30 | 0.2 | 0.9893 | 0.9825 | False |
| gauss | 0.10 | 0.3 | 0.9995 | 1.0013 | False |
| ecp | 0.10 | 0.2 | 0.9995 | 0.9929 | False |
| analytic | 0.03 | 0.2 | 0.9920 | 0.9857 | False |
| ttc | 0.03 | 0.2 | 0.9943 | 0.9849 | False |
| social_mask | 0.10 | 0.2 | 0.9951 | 0.9843 | False |

说明：Stage C 的选择规则是优先满足 `ADE/FDE <= 1.05 * baseline`，再按碰撞综合分数选择。当前 8 个 loss 全部没有触发 `accuracy_tradeoff=True`。

## Main Comparison

正数表示相对同配置 baseline 改善；负数表示变差。ADE/FDE improvement 按 `1 - ratio` 计算，collision reduction 按相对 baseline 的下降比例计算。

| Method | Config | ADE | FDE | ADE improv. % | FDE improv. % | ColRate red. % | Penetration red. % | MinDist_p10 improv. % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | baseline | 0.478 | 0.854 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hinge | lambda=0.30, d_min=0.2 | 0.478 | 0.861 | 0.260 | 0.248 | 7.865 | 8.064 | 3.125 |
| analytic | lambda=0.03, d_min=0.2 | 0.473 | 0.851 | 1.622 | 1.955 | 7.325 | 6.935 | 2.433 |
| ecp | lambda=0.10, d_min=0.2 | 0.474 | 0.855 | 0.880 | 0.728 | 7.176 | 5.916 | 1.518 |
| gauss | lambda=0.10, d_min=0.3 | 0.479 | 0.867 | 0.488 | 0.202 | 7.024 | 6.514 | 2.546 |
| social_mask | lambda=0.10, d_min=0.2 | 0.462 | 0.824 | 3.181 | 3.773 | 1.703 | 3.436 | 1.569 |
| exp | lambda=0.30, d_min=0.2 | 0.464 | 0.824 | 2.701 | 3.649 | 2.337 | 2.773 | 1.251 |
| inv | lambda=0.30, d_min=0.2 | 0.470 | 0.848 | 2.049 | 2.119 | 2.199 | 2.711 | 2.111 |
| ttc | lambda=0.03, d_min=0.2 | 0.471 | 0.832 | 1.456 | 2.745 | -1.696 | -1.100 | -0.569 |

## Stability Across Datasets

下表统计 5 个测试场景中，有多少个场景相对 baseline 得到改善或满足约束。

| Method | ADE <= baseline scenes | FDE <= baseline scenes | ADE/FDE within 5% scenes | ColRate improved scenes | Penetration improved scenes | MinDist_p10 improved scenes |
|---|---:|---:|---:|---:|---:|---:|
| hinge | 2 | 3 | 4 | 3 | 4 | 5 |
| analytic | 4 | 3 | 4 | 3 | 3 | 3 |
| ecp | 3 | 2 | 4 | 3 | 3 | 4 |
| gauss | 3 | 3 | 4 | 3 | 4 | 4 |
| social_mask | 4 | 3 | 5 | 2 | 3 | 3 |
| exp | 3 | 2 | 5 | 2 | 2 | 3 |
| inv | 3 | 3 | 4 | 3 | 3 | 5 |
| ttc | 2 | 3 | 5 | 2 | 3 | 3 |

## Ranking By Question

| Question | Best method | Evidence |
|---|---|---|
| 最强碰撞风险降低 | hinge | ColRate -7.87%, penetration -8.06%, MinDist_p10 +3.13%; ADE/FDE 基本贴近 baseline |
| 最强 ADE/FDE 表现 | social_mask / exp | social_mask ADE -3.18%, FDE -3.77%; exp ADE -2.70%, FDE -3.65% |
| 精度和碰撞平衡 | analytic / ecp / gauss | 碰撞率约下降 7.0%-7.3%，ADE/FDE 均值仍优于或接近 baseline |
| 当前不建议直接采用 | ttc | ADE/FDE 改善，但 ColRate +1.70%、penetration +1.10%，碰撞风险变差 |

## Interpretation

1. `hinge` 是当前最强的 collision-risk 方法：它在平均 ADE/FDE 几乎不变的情况下，取得最大的 ColRate reduction、penetration reduction 和 MinDist_p10 improvement。适合作为 report 的主推 loss。

2. `analytic`、`ecp`、`gauss` 是稳健的第二梯队：它们的碰撞风险降低幅度接近 `hinge`，同时 ADE/FDE 均值不比 baseline 差太多。需要注意的是，它们在个别 scene，尤其 ETH，上可能出现 ADE/FDE 变差，因此报告里建议展示 per-dataset bar plot 或散点图，而不是只写全局平均。

3. `social_mask`、`exp`、`inv` 对 ADE/FDE 更友好：这组方法证明 collision-aware training 不一定牺牲预测精度，但碰撞风险改善不如 `hinge/analytic/ecp/gauss` 明显。可以作为“精度优先”的对照组。

4. `ttc` 当前不是正例：它的 ADE/FDE 均值改善，但碰撞指标整体变差。这说明“速度接近性”单独作为惩罚可能不够稳定，后续需要结合空间 margin、social mask 或重新调 `ttc_threshold/ttc_beta`。

## Suggested Report Claim

可以写成：

> Compared with a same-configuration Social-STGCNN baseline, several collision-aware losses preserve ADE/FDE while reducing collision-risk metrics. The hinge collision loss achieves the strongest aggregate safety improvement, reducing collision rate by 7.87%, mean penetration by 8.06%, and improving MinDist_p10 by 3.13%, with ADE/FDE within about 1% of baseline.

更谨慎的中文表述：

> 在同一训练流程和同一评估设置下，部分碰撞感知损失函数能够在不显著损失 ADE/FDE 的情况下改善预测轨迹的碰撞风险。其中 hinge loss 的综合效果最好；analytic、ecp、gauss 也表现出较明显的碰撞风险降低。该结论基于 K=20、单 seed、本地 CUDA 复现实验，后续可用 K=100 或多 seed 做稳健性验证。

## Recommended Figures

报告中建议放以下图：

- `figures/ade_vs_mean_penetration_k20.png`：展示精度与碰撞严重度的 tradeoff。
- `figures/colrate_by_dataset_k20.png`：展示不同数据集上的碰撞率变化，避免平均值掩盖场景差异。
- `figures/mindist_p10_by_dataset_k20.png`：展示低分位最小距离，强调尾部风险改善。

## Files Produced For This Comparison

- `results/model_comparison_k20.csv`
- `results/model_comparison_consistency_k20.csv`
- `Model_Comparison_K20.md`
