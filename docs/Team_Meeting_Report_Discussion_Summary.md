# Collision-Aware Trajectory Prediction 报告会议总结

会议目标：让组员快速对齐最终报告的主线、实验结果、图表解读、局限性，以及提交前还需要谁做什么。

## 1. 一句话主线

我们的最终贡献不是重新比较 Social-STGCNN、GAT、Social-BiGAT 谁更强，而是在 **固定 Social-STGCNN backbone** 的前提下，系统研究：

> 加入 collision-aware loss 后，模型能否在 ADE/FDE 不明显变差的情况下，降低预测轨迹中的碰撞风险？

最终答案：

> 可以。ECP、hinge、analytic、gauss 这几类 collision-aware loss 在 full 250-epoch dataset-wise K=20 实验中，基本保持 ADE/FDE，同时明显降低 collision rate、penetration，并改善低分位最小距离。TTC 是一个重要反例：它改善了 ADE/FDE，但碰撞指标变差，说明 ADE/FDE 不能替代碰撞风险评估。

## 2. 为什么我们要这样改题目

TA feedback 提醒我们：

- Social-STGCNN 原论文已经比较过 GAT / Social-BiGAT。
- 如果我们只是再做一遍 GAT vs Social-STGCNN，对 final project 的贡献不够清晰。
- Social-BiGAT 等 GAT-based 方法并没有显式使用 collision avoidance。

所以报告中应明确写：

- 我们不主张重新打榜。
- 我们的贡献是 **objective design**：在 Social-STGCNN 上加入碰撞风险相关的训练目标。
- 我们的验证重点是：accuracy-safety tradeoff，而不是 SOTA 模型比较。

## 3. 方法概述

Backbone 固定：

- Social-STGCNN
- 8 observed steps / 12 predicted steps
- Gaussian relative displacement output
- 250 epochs
- SGD lr=0.01
- StepLR, lr_sh_rate=150
- seed=0
- K=20 as main evaluation

训练目标：

```text
L = L_NLL + lambda * L_collision
```

我们测试了 8 种 collision-aware loss：

| Loss | 类型 | 直觉 |
|---|---|---|
| hinge | distance barrier | 距离小于 d_min 时二次惩罚 |
| exp | distance barrier | 平滑指数排斥 |
| inv | distance barrier | 反距离排斥 |
| gauss | distance barrier | 高斯势能形式的近距离惩罚 |
| ecp | probabilistic | Monte Carlo 估计碰撞概率 |
| analytic | probabilistic | 从 Gaussian 输出解析近似碰撞概率 |
| ttc | dynamic | 惩罚低 time-to-collision 的 approaching pairs |
| social_mask | semantic | GT 中真实近距离行人对降低惩罚权重 |

## 4. 实验设计

我们有三组实验结果：

| 实验 | 作用 | 是否作为主结论 |
|---|---|---|
| Local global 40-run K20 | 所有 loss 先在 UNIV 上统一搜参，再评估 5 个数据集 | 辅助证据 |
| Local dataset-wise tuning K20 | 每个 loss × dataset 单独调参，最终只用 full 250-epoch 模型 | 主结果 |
| Colab K20/K100 | 独立环境复现 + K=100 sampling sensitivity | 鲁棒性/局限性讨论 |

主结果采用 dataset-wise full 250-epoch K=20：

- 120 个 40-epoch short runs 只用于筛选。
- 最多 12 个 full 250-epoch confirmation。
- 最终报告只把 full checkpoint test 结果作为正式结论。

## 5. 核心定量结果

主表来自 `datasetwise_method_summary_k20.csv`。

| Method | ADE ratio | FDE ratio | ColRate reduction | MeanPen reduction | MinDist-p10 improvement |
|---|---:|---:|---:|---:|---:|
| ecp | 0.999 | 0.999 | 8.41% | 6.76% | 2.39% |
| hinge | 0.998 | 0.998 | 7.90% | 8.09% | 3.02% |
| analytic | 0.984 | 0.980 | 7.33% | 6.93% | 2.43% |
| gauss | 0.990 | 0.992 | 6.72% | 7.18% | 2.50% |
| exp | 0.973 | 0.964 | 2.34% | 2.77% | 1.25% |
| inv | 0.980 | 0.979 | 2.20% | 2.71% | 2.11% |
| social_mask | 0.982 | 0.983 | 1.21% | 1.76% | 2.42% |
| ttc | 0.977 | 0.966 | -1.32% | -0.37% | 1.48% |

会议中建议重点讲：

- **ECP**：collision rate 降幅最大，ADE/FDE 几乎不变。
- **hinge**：penetration 降幅最大，MinDist-p10 提升最好。
- **analytic**：不需要 sampling，仍然同时改善 ADE/FDE 和碰撞指标，方法上很漂亮。
- **gauss**：稳定的 smooth repulsion baseline。
- **ttc**：反例，说明“看起来合理的 safety loss”不一定真的降低碰撞风险。

## 6. 图表讲解顺序

建议开会按下面顺序讲报告里的图：

1. **Method overview**
   - 说明 backbone 不变，只是在 Gaussian future output 上加 collision-aware branch。

2. **Accuracy-safety tradeoff scatter**
   - 横轴 ADE ratio，纵轴 collision reduction。
   - 好方法应该在 ADE ratio 接近或小于 1，同时 collision reduction 大于 0。
   - 用这张图强调：我们没有用碰撞安全性换取明显精度下降。

3. **Collision metric bars**
   - 直接展示不同 loss 在 ColRate、penetration、MinDist-p10 上的改善。
   - ECP / hinge / analytic / gauss 是主要正例。

4. **Per-dataset plots**
   - 强调不同场景差异很大。
   - UNIV 很拥挤，raw collision rate 高，因此要看 excess collision / penetration。

5. **Dataset-method heatmap**
   - 没有一个 loss 对所有 dataset 都绝对最强。
   - 但 ECP / hinge / analytic / gauss 这个家族反复表现较好。

6. **K20 vs K100 sensitivity**
   - K=100 会采到更多 rare unsafe samples。
   - 所以 K100 结果更保守，也暴露了 tail risk 控制还不够。

7. **Trajectory case studies**
   - 这是给直觉最强的图。
   - 展示 baseline sampled futures 有明显重叠，而 collision-aware loss 的 sampled futures 更分开。

## 7. 定性案例

报告中选了 3 个 GT 无碰撞但 baseline 高风险的例子：

| Case | Dataset / step | Method | ColRate | MeanPen | MinDist-p10 |
|---|---|---|---|---|---|
| 1 | Hotel step 243 | ECP | 0.60 -> 0.00 | 0.0362 -> 0.0000 | 0.082 -> 0.303 |
| 2 | Zara2 step 692 | Hinge | 0.80 -> 0.25 | 0.0500 -> 0.0162 | 0.023 -> 0.097 |
| 3 | Hotel step 183 | Gauss | 0.70 -> 0.20 | 0.0408 -> 0.0135 | 0.076 -> 0.138 |

讨论重点：

- 这些图不是说 collision-aware loss “完全修复”所有轨迹。
- 更准确的说法是：它减少了最密集、最不合理的 sampled futures，同时保持大方向不偏离 GT。

## 8. 需要诚实说明的局限

必须在报告和 presentation 中主动说：

- 只有 single seed。
- K=20 是主结果，K=100 只是 sensitivity check。
- 碰撞阈值固定为 0.2m。
- dataset-wise tuning 不是 exhaustive full-grid。
- UNIV 的 GT 本身很拥挤，所以 raw collision rate 不能单独解释。
- social_mask 使用 GT 信息作为训练监督，和纯 prediction-only loss 应区别解释。

这部分不要藏。课程 rubric 更看重我们是否能解释结果，而不是结果是否完美。

## 9. 建议会议讨论问题

建议和组员确认以下几点：

1. **报告主 claim 是否足够保守？**
   - 推荐 claim：
     > Several collision-aware losses preserve ADE/FDE while reducing collision-risk metrics under the same Social-STGCNN training setup.
   - 不推荐 claim：
     > Our model outperforms Social-BiGAT / GAT SOTA.

2. **是否把 ECP 和 hinge 作为两个主方法？**
   - ECP：最大 collision-rate reduction。
   - hinge：最大 penetration reduction 和 MinDist-p10 improvement。

3. **TTC 要不要作为 negative result 强调？**
   - 推荐保留。
   - 它能很好支撑“我们不是只挑好看的结果，而是在分析 loss design”。

4. **K100 结果如何表述？**
   - 推荐说：K100 reveals remaining tail-risk sensitivity。
   - 不要说 K100 完全否定 K20。

5. **最终提交版本是否还需要压缩图表数量？**
   - 当前报告是 6 页，已经到上限。
   - 如果模板排版变化导致超过 6 页，优先删 K100 table 或缩小 qualitative cases。

## 10. 分工建议

可以按下面分配：

| 任务 | 建议负责人 | 内容 |
|---|---|---|
| Introduction / Related Work | 1 人 | 强调 TA feedback 后的 contribution shift |
| Method | 1 人 | 讲 8 个 loss 和训练目标 |
| Experiments | 1 人 | 讲 dataset-wise tuning、K20/K100、metrics |
| Results / Discussion | 1-2 人 | 讲主表、图表、TTC 反例、UNIV 特殊性 |
| Final polish | 1 人 | 检查 6 页限制、引用、图表编号、语言一致性 |

## 11. 会后待办

建议会后完成：

- [ ] 全组确认 final claim wording。
- [ ] 检查 final PDF 是否严格 6 页以内。
- [ ] 确认课程是否要求必须用 Overleaf 模板；如果必须，迁移当前 `main.tex`。
- [ ] 每位组员快速读一遍 limitations，确保 presentation 时口径一致。
- [ ] 如果还有时间，补一句 future work：multi-seed、K100-tail-aware loss、body-size-aware collision threshold。

## 12. 文件位置

最终 6 页报告：

```text
D:\Project\Collision-Aware-Trajectory-Prediction\report\main.pdf
```

给队友的完整压缩包：

```text
D:\Project\team_handoff_code_results_report_20260501.zip
```

报告源码：

```text
D:\Project\Collision-Aware-Trajectory-Prediction\report\main.tex
```

会议时建议直接打开：

```text
report/main.pdf
Team_Meeting_Report_Discussion_Summary.md
```

