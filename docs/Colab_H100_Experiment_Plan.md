# Colab Pro H100 Collision-Aware 实验计划

更新时间：2026-04-27

## 1. 实验目标

使用 Google Colab Pro 的 H100 环境完成一套可复现、可断点续跑、可直接用于 report 分析的 collision-aware trajectory prediction 实验。

目标机器配置：

- CPU：12 cores
- RAM：167 GB
- GPU：H100，80 GB VRAM

核心目标：

- baseline 训练流程保持与 Social-STGCNN paper/official repo 一致。
- 对当前 8 种 collision-aware loss 做小验证集超参调优，尽可能覆盖合理参数范围。
- 加入预测后处理方法，例如 `pp_2x`，作为不改模型参数的 inference-time patch。
- 保存完整训练、评估、可视化和中间结果，供后续 report 使用。
- 目标是在 24 小时内完成一版完整可分析结果。

参考：

- Social-STGCNN paper: https://openaccess.thecvf.com/content_CVPR_2020/html/Mohamed_Social-STGCNN_A_Social_Spatio-Temporal_Graph_Convolutional_Neural_Network_for_Human_CVPR_2020_paper.html
- Official repo: https://github.com/abduallahmohamed/Social-STGCNN

## 2. Paper-Aligned 固定训练流程

所有 baseline 和 collision-aware loss 必须保持相同主训练配置：

```bash
--obs_seq_len 8
--pred_seq_len 12
--n_stgcnn 1
--n_txpcnn 5
--num_epochs 250
--lr 0.01
--use_lrschd
--lr_sh_rate 150
```

对应 paper/official setup：

- 观察 8 帧，预测 12 帧。
- 1 层 ST-GCNN + 5 层 TXP-CNN。
- SGD optimizer。
- 初始学习率 0.01。
- 150 epoch 后 learning rate 乘以 0.2。
- 训练 250 epochs。
- 主评估使用 20 samples 计算 ADE/FDE。

baseline：

```bash
python train.py \
  --dataset eth \
  --tag baseline-eth-seed0 \
  --collision_loss none \
  --lambda_col 0 \
  --num_epochs 250 \
  --lr 0.01 \
  --use_lrschd \
  --lr_sh_rate 150
```

注意：

- 不使用 paper 数值作为主要对照。
- 所有结论都和当前代码、当前环境下重新训练的 self-trained baseline 比较。
- 推荐在 Colab notebook 中给 `train.py` 补充 `--seed`，主实验固定 `seed=0`。

## 3. 当前 8 种 Loss 与调参范围

当前 collision-aware loss：

| Loss | 类型 | 主要超参 |
|---|---|---|
| `hinge` | 距离 hard-margin | `lambda_col`, `d_min` |
| `exp` | 指数距离惩罚 | `lambda_col`, `d_min` |
| `inv` | 反距离惩罚 | `lambda_col`, `d_min` |
| `gauss` | 高斯核距离惩罚 | `lambda_col`, `d_min` |
| `ecp` | 采样式碰撞概率 | `lambda_col`, `d_min`, `ecp_k` |
| `analytic` | 解析碰撞概率近似 | `lambda_col`, `d_min`, `analytic_beta` |
| `ttc` | time-to-collision | `lambda_col`, `d_min`, `ttc_threshold`, `ttc_beta` |
| `social_mask` | GT social group mask | `lambda_col`, `d_min`, `d_group`, `mask_weight`, `base_loss` |

baseline 不属于 collision-aware loss：

```text
collision_loss = none
lambda_col = 0
```

推荐超参范围：

```text
lambda_col = 0.03, 0.1, 0.3, 1.0
d_min = 0.15, 0.2, 0.3, 0.5
ecp_k = 5, 10
analytic_beta = 5, 10, 20
ttc_threshold = 1.0, 2.0, 3.0
ttc_beta = 5.0, 10.0
d_group = 0.4, 0.5, 0.7
mask_weight = 0.0, 0.1, 0.25
base_loss = hinge, gauss, ttc
```

## 4. Colab Notebook 结构

计划创建：

```text
Colab_H100_Collision_Experiments.ipynb
```

Notebook 分区：

1. Environment setup
   - 检查 GPU：`nvidia-smi`
   - 检查 PyTorch/CUDA
   - 安装依赖
   - 设置随机种子

2. Google Drive 持久化
   - mount Drive
   - 设置 `PROJECT_DIR`
   - 设置 `RUN_ROOT`
   - 所有 checkpoint/logs/results 保存到 Drive

3. Code patch / helper scripts
   - 补充 seed 参数
   - 生成 Colab runner
   - 生成 enhanced evaluator
   - 生成 post-processing evaluator
   - 生成 plotting/report helpers

4. Manifest-driven experiment runner
   - 使用 `manifest.csv` 管理每个 run
   - 如果 checkpoint 和 `complete.flag` 存在，则自动跳过
   - 支持 runtime 中断后继续跑

5. Stage A: self-trained baseline
   - 5 scenes
   - `eth`, `hotel`, `univ`, `zara1`, `zara2`

6. Stage B: 8 loss screening
   - 在 `eth` 和 `univ` 上调参
   - 使用 validation split 选超参
   - 不使用 test split 调参

7. Stage C: controlled fine tuning
   - 对 Stage B 前 3 个 config 做小范围细调

8. Stage D: final training and test evaluation
   - baseline + top 3 collision configs
   - 5 scenes
   - K=20 主结果
   - K=100 稳健性结果

9. Post-processing evaluation
   - `none`
   - `pp_1x`
   - `pp_2x`
   - `pp_3x`

10. Report-ready plots and exports
   - CSV tables
   - LaTeX tables
   - figures
   - qualitative trajectory cases

## 5. 实验阶段设计

### Stage A: Baseline

训练 5 个 baseline：

```text
baseline-eth-seed0
baseline-hotel-seed0
baseline-univ-seed0
baseline-zara1-seed0
baseline-zara2-seed0
```

输出：

```text
results/stageA_baseline_val_k20.csv
results/stageA_baseline_test_k20.csv
```

### Stage B: Screening

只在两个代表性场景上筛选：

- `eth`：相对稀疏。
- `univ`：相对密集，碰撞风险高。

初筛策略：

- 所有 loss 先固定 `d_min=0.2`。
- 距离型 loss 扫 `lambda_col = 0.03, 0.1, 0.3, 1.0`。
- `ecp` 扫：

```text
lambda_col = 0.03, 0.1, 0.3, 1.0
ecp_k = 5, 10
```

- `analytic` 扫：

```text
lambda_col = 0.03, 0.1, 0.3, 1.0
analytic_beta = 5, 10
```

- `ttc` 扫：

```text
lambda_col = 0.03, 0.1, 0.3, 1.0
ttc_threshold = 1.0, 2.0, 3.0
ttc_beta = 5.0
```

- `social_mask` 扫：

```text
lambda_col = 0.03, 0.1, 0.3, 1.0
base_loss = hinge, gauss, ttc
d_group = 0.5
mask_weight = 0.1
```

预计训练量约 100-120 runs。

筛选标准：

- 首先保留 ADE/FDE 不超过 baseline validation 的 105% 的配置。
- 然后按 `MeanPenetration` 降幅排序。
- 再按 `ColRate_avg`, `MeanColFrames_pct`, `NearColRate`, `MinDist_p5` 辅助排序。

输出：

```text
results/stageB_screen_val_k20.csv
results/stageB_selected_configs.csv
```

### Stage C: Fine Tuning

只对 Stage B 前 3 个 config 细调。

每个 config 扫：

```text
d_min = 0.15, 0.2, 0.3, 0.5
```

如果 top config 属于特殊 loss，再加专属微调：

- `analytic`: `analytic_beta = 5, 10, 20`
- `ttc`: `(ttc_threshold, ttc_beta) = (1,5), (2,5), (3,5), (2,10)`
- `social_mask`: `(base_loss, d_group, mask_weight) = (hinge,0.5,0.1), (gauss,0.5,0.1), (ttc,0.5,0.1), (hinge,0.7,0.1), (hinge,0.5,0.25)`

硬上限：

```text
Stage C <= 30 training runs
```

输出：

```text
results/stageC_finetune_val_k20.csv
results/stageC_final_candidates.csv
```

### Stage D: Final 5-Scene Training

最终训练：

- baseline 复用 Stage A。
- top 3 collision configs 在 5 scenes 上训练。

训练量：

```text
5 baseline + 5 scenes x 3 configs = 20 total model families
baseline already trained, so新增约 15 runs
```

测试：

```text
K=20: paper-aligned main result
K=100: robustness result
```

输出：

```text
results/stageD_final_test_k20.csv
results/stageD_final_test_k100.csv
```

## 6. Post-Processing 设计

post-processing 不改变模型参数，只修改预测轨迹坐标。

目标：

- 检查简单 inference-time collision repair 是否能显著降低碰撞风险。
- 分析其对 ADE/FDE 的副作用。
- 和 collision-aware training 区分：training-time improvement vs inference-time patch。

模式：

```text
pp_none
pp_1x
pp_2x
pp_3x
```

以 `pp_2x` 为例：

- 若两人距离 `d=0.15m`，碰撞阈值 `d_col=0.2m`。
- penetration = `0.2 - 0.15 = 0.05m`。
- `pp_2x` 推开总量 = `2 * 0.05 = 0.1m`。
- 推开后距离约 `0.25m`。
- 两个行人沿连线方向各移动 `0.05m`。

实现原则：

- 对每个未来时间步独立处理。
- 只处理 `d < d_col` 的 pair。
- 若多个 pair 同时冲突，累加位移后统一应用。
- 设置最大单步位移上限，例如 `max_shift_per_step=0.3m`，避免轨迹被过度扭曲。

额外保存 post-processing 指标：

- `PPShift_mean`
- `PPShift_max`
- `PPAffectedPairFrames_pct`
- `PPAffectedAgents_pct`
- post-processing 前后 ADE/FDE 差值
- post-processing 前后 collision metrics 差值

## 7. Report 需要保存的数据

训练数据：

- 每个 epoch 的 train loss。
- 每个 epoch 的 val loss。
- best val epoch。
- best val loss。
- 学习率变化。
- 完整 args/config。

预测质量指标：

- ADE
- FDE
- per-scene ADE/FDE
- average ADE/FDE
- K=20 和 K=100 对比

碰撞风险指标：

- `ColRate_avg`
- `ColRate_minADE`
- `MeanPenetration`
- `MaxPenetration`
- `MeanColFrames_pct`
- `NearColRate`
- `MinDist_mean`
- `MinDist_median`
- `MinDist_p5`
- `MinDist_p10`
- `MinDist_p25`
- `MinTTC`
- `MeanTTC`
- `ColProb_avg`
- `ColProb_max`

GT 参照指标：

- `GT_ColRate`
- `GT_MeanPenetration`
- `GT_MeanColFrames_pct`
- `GT_MinDist_p5`

衍生指标：

- `ExcessColRate = PredColRate - GTColRate`
- `ExcessPenetration = PredMeanPenetration - GTMeanPenetration`
- `ADE_ratio = ADE / ADE_baseline`
- `FDE_ratio = FDE / FDE_baseline`
- `ColRate_reduction_pct`
- `Penetration_reduction_pct`

qualitative 数据：

- observed trajectory
- ground truth future
- sampled predictions
- minADE sample
- most-colliding sample
- post-processed prediction
- per-scene selected examples

## 8. Report 可视化建议

Paper-style 表格：

- 5 scenes 的 ADE/FDE 表。
- Average ADE/FDE。
- 与 self-trained baseline 的百分比变化。

Collision-risk 表格：

- 5 scenes 的 `ColRate_avg`, `MeanPenetration`, `MeanColFrames_pct`。
- Average collision metrics。
- 与 baseline 的百分比变化。

Pareto 图：

- x-axis: ADE 或 FDE。
- y-axis: `ColRate_avg` 或 `MeanPenetration`。
- 每个点是一个 config。
- 标出 baseline、best loss、post-processing variants。

MinDist 分布：

- violin plot 或 box plot。
- 比较 baseline vs loss vs post-processing。
- 重点看 `p5/p10` 下尾部。

Post-processing trade-off：

- x-axis: PP strength (`none`, `1x`, `2x`, `3x`)。
- left y-axis: collision risk。
- right y-axis: ADE/FDE degradation。

训练曲线：

- train loss vs epoch。
- val loss vs epoch。
- baseline 与最终 loss 对比。

qualitative trajectory figures：

- baseline collision case。
- collision-aware loss 修复 case。
- post-processing 修复 case。
- post-processing 伤害 ADE 的 failure case。

## 9. 断点续跑与保存规范

每个 run 保存：

```text
checkpoint/<tag>/val_best.pth
checkpoint/<tag>/args.pkl
checkpoint/<tag>/metrics.pkl
checkpoint/<tag>/constant_metrics.pkl
logs/<tag>.out.log
logs/<tag>.err.log
results/per_run/<tag>_val_k20.csv
results/per_run/<tag>_test_k20.csv
results/per_run/<tag>_test_k100.csv
complete_flags/<tag>.done
```

总表：

```text
results/manifest.csv
results/stageA_baseline_val_k20.csv
results/stageB_screen_val_k20.csv
results/stageC_finetune_val_k20.csv
results/stageD_final_test_k20.csv
results/stageD_final_test_k100.csv
results/postprocess_test_k20.csv
results/postprocess_test_k100.csv
results/selected_configs.csv
results/report_summary.md
```

断点续跑规则：

- 若 `complete_flags/<tag>.done` 存在，跳过训练。
- 若 checkpoint 存在但 `.done` 不存在，检查 log 是否到 epoch 249。
- 若未完整训练，则重新训练该 tag。
- evaluation 同理，若对应 CSV 存在且行数完整，则跳过。

## 10. 运行时间预估

本机 CPU 已有经验：

- 单 run 约 25-40 分钟。
- 并行 3 个 run 后 Stage 2 lambda 30 runs 约数小时级。

Colab H100 预估：

- 模型很小，GPU 计算不是主要瓶颈。
- 主要瓶颈可能是 Python 数据处理、graph 构造、DataLoader 和 evaluation sampling。
- 保守估计单 run 约 3-8 分钟。

预计耗时：

| 阶段 | runs | 预计时间 |
|---|---:|---:|
| Stage A baseline | 5 | 0.5-1 小时 |
| Stage B screening | 100-120 | 4-8 小时 |
| Stage C fine tuning | <=30 | 1.5-3 小时 |
| Stage D final training | 15 new runs | 1-2 小时 |
| K=20/K=100 evaluation | - | 2-5 小时 |
| plotting/export | - | 0.5-1 小时 |

总计：

```text
约 10-20 小时
```

留出 Colab I/O、Drive 写入和 runtime 抖动后，目标仍是：

```text
24 小时内完成
```

## 11. 成功标准

最终希望找到至少一种配置满足：

- ADE/FDE 不输给 self-trained baseline：

```text
ADE <= 1.05 * ADE_baseline
FDE <= 1.05 * FDE_baseline
```

- 碰撞风险明显改善：

```text
ColRate_avg 下降 >= 20%
或 MeanPenetration 下降 >= 20%
```

- 如果 GT collision 很高，则重点看：

```text
ExcessColRate
ExcessPenetration
```

报告表述必须避免把单 seed 结果说成统计显著。推荐表述：

```text
在单 seed、同配置、同环境下，某些 collision-aware loss 在保持 ADE/FDE 非劣的同时，明显降低了预测碰撞风险。
```
