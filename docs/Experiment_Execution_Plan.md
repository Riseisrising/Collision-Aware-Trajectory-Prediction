# Collision-Aware Trajectory Prediction 实验执行计划

更新时间：2026-04-27

## 1. 实验目标

本实验只比较在同一代码、同一数据划分、同一训练配置、同一硬件环境下重新训练得到的模型，不使用论文结果或预训练 checkpoint 作为主对照。

核心目标：

- 复现一个可靠的 self-trained baseline。
- 系统筛选当前实现的 collision-aware loss。
- 找到至少一种配置，使 ADE/FDE 不明显差于 baseline，同时碰撞风险指标明显优于 baseline。
- 保存训练过程、checkpoint、日志和评估 CSV，便于后续复查和画图分析。

最终判断标准：

- ADE/FDE 非劣：候选模型 ADE 和 FDE 均不超过同场景 baseline 的 `105%`。
- 碰撞风险改善：候选模型在 `ColRate_avg` 或 `MeanPenetration` 上相对 baseline 至少下降 `20%`。
- 最终报告以 5 个场景、1 次训练（`rep0`）的单 seed 对比为准；不做跨 seed 统计显著性声明。

## 2. 固定全局配置

所有 loss 必须使用同一个学习率调度器：

```powershell
--num_epochs 250 --lr 0.01 --use_lrschd --lr_sh_rate 150
```

固定训练参数：

- 数据集场景：`eth`, `hotel`, `univ`, `zara1`, `zara2`
- 模型结构：沿用 `train.py` 默认参数
- 预测长度：`obs_seq_len=8`, `pred_seq_len=12`
- 主评估采样数：`ksteps=20`
- 最终稳健性评估：`ksteps=100`
- 碰撞阈值：`d_col=0.2`
- 近碰撞阈值：`d_near=0.5`，在 `metrics.py` 内部使用
- 时间步长：`dt=0.4`

运行前准备：

```powershell
New-Item -ItemType Directory -Force logs, results | Out-Null
$env:KMP_DUPLICATE_LIB_OK="TRUE"
```

并行运行建议：

- 本机当前检测到 `16` 个逻辑处理器。
- 默认使用进程级并行：`MaxParallel=3`，每个训练进程 `ThreadsPerRun=4`。
- 不建议让每个训练进程默认占满全部 CPU 线程，否则多个 run 同时跑时会互相抢线程，反而变慢。
- 如果机器仍然很空闲，可以把 `MaxParallel` 提到 `4`，但先不要超过 `4`。

统一线程限制：

```powershell
$MaxParallel=3
$ThreadsPerRun=4
$env:OMP_NUM_THREADS="$ThreadsPerRun"
$env:MKL_NUM_THREADS="$ThreadsPerRun"
$env:OPENBLAS_NUM_THREADS="$ThreadsPerRun"
$env:NUMEXPR_NUM_THREADS="$ThreadsPerRun"
$env:KMP_DUPLICATE_LIB_OK="TRUE"
```

说明：当前 `train.py` 还没有 `--seed` 参数，所以本文档统一只使用 `rep0` 表示单次训练编号。如果后续补充 `--seed`，可以再扩展为多 seed 实验，并把 seed 写入 tag 和 `args.pkl`。

## 3. 当前 Loss 清单与超参

当前 `LOSS_REGISTRY` 中共有 8 种 collision-aware loss，baseline 使用 `none`。

| 组别 | `--collision_loss` | 必要参数 | 可扫参数 | 备注 |
|---|---|---|---|---|
| baseline | `none` | `--lambda_col 0` | 无 | 主对照模型 |
| 距离惩罚 | `hinge` | `--lambda_col`, `--d_min` | `lambda_col`, `d_min` | 距离小于阈值时线性惩罚 |
| 距离惩罚 | `exp` | `--lambda_col`, `--d_min` | `lambda_col`, `d_min` | 指数型近距离惩罚 |
| 距离惩罚 | `inv` | `--lambda_col`, `--d_min` | `lambda_col`, `d_min` | 反距离惩罚，可能较不稳定 |
| 距离惩罚 | `gauss` | `--lambda_col`, `--d_min` | `lambda_col`, `d_min` | 高斯核型近距离风险 |
| 采样概率 | `ecp` | `--lambda_col`, `--d_min`, `--ecp_k` | `lambda_col`, `d_min`, `ecp_k` | 当前 CLI 未暴露 ECP beta |
| 解析概率 | `analytic` | `--lambda_col`, `--d_min`, `--analytic_beta` | `lambda_col`, `d_min`, `analytic_beta` | 直接使用预测 Gaussian 分布近似碰撞概率 |
| TTC | `ttc` | `--lambda_col`, `--d_min`, `--ttc_threshold`, `--ttc_beta` | `lambda_col`, `ttc_threshold`, `ttc_beta` | 只惩罚正在靠近的 pair |
| social mask | `social_mask` | `--lambda_col`, `--d_min`, `--d_group`, `--mask_weight`, `--base_loss` | 全部 | 使用 GT 距离降低同组近距离惩罚权重 |

推荐默认值：

```powershell
--d_min 0.2
--ecp_k 10
--analytic_beta 10
--ttc_threshold 2.0
--ttc_beta 5.0
--d_group 0.5
--mask_weight 0.1
--base_loss hinge
```

## 4. 实验阶段

### Stage 0：Self-Trained Baseline 复现

先训练 ETH 和 UNIV，用于确认当前环境下的 baseline 是否稳定；通过后再补齐 5 个场景。

单次 baseline 命令模板：

```powershell
$scene="eth"
$rep="rep0"
$tag="stage0-baseline-$scene-$rep"
python train.py --dataset $scene --tag $tag --collision_loss none --lambda_col 0 --num_epochs 250 --lr 0.01 --use_lrschd --lr_sh_rate 150 1> "logs\$tag.out.log" 2> "logs\$tag.err.log"
```

ETH/UNIV baseline：

```powershell
foreach ($scene in @("eth","univ")) {
  $rep="rep0"
  $tag="stage0-baseline-$scene-$rep"
  python train.py --dataset $scene --tag $tag --collision_loss none --lambda_col 0 --num_epochs 250 --lr 0.01 --use_lrschd --lr_sh_rate 150 1> "logs\$tag.out.log" 2> "logs\$tag.err.log"
}
```

评估：

```powershell
python eval_all.py --pattern ".\checkpoint\stage0-baseline-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "results\stage0_baseline_k20.csv"
```

Stage 0 验收：

- 每个 checkpoint 目录存在 `val_best.pth`, `args.pkl`, `metrics.pkl`, `constant_metrics.pkl`。
- 每个 run 有对应的 `.out.log` 和 `.err.log`。
- ADE/FDE 和碰撞指标已写入 `results\stage0_baseline_k20.csv`。

### Stage 1：Loss 类型初筛

在 `eth` 和 `univ` 上筛选所有 loss。为了避免单个 `lambda_col` 造成误判，每个 loss 先跑两个权重：`0.1` 和 `1.0`。其他参数使用默认值。

```powershell
$scenes=@("eth","univ")
$losses=@("hinge","exp","inv","gauss","ecp","analytic","ttc","social_mask")
$lambdas=@("0.1","1.0")

foreach ($scene in $scenes) {
  foreach ($lossName in $losses) {
    foreach ($lambda in $lambdas) {
      $lambdaTag=$lambda.Replace(".","p")
      $tag="stage1-$scene-$lossName-lam$lambdaTag-rep0"
      $extra=@()
      if ($lossName -eq "ecp") { $extra += @("--ecp_k","10") }
      if ($lossName -eq "analytic") { $extra += @("--analytic_beta","10") }
      if ($lossName -eq "ttc") { $extra += @("--ttc_threshold","2.0","--ttc_beta","5.0") }
      if ($lossName -eq "social_mask") { $extra += @("--d_group","0.5","--mask_weight","0.1","--base_loss","hinge") }

      python train.py --dataset $scene --tag $tag --collision_loss $lossName --lambda_col $lambda --d_min 0.2 --num_epochs 250 --lr 0.01 --use_lrschd --lr_sh_rate 150 @extra 1> "logs\$tag.out.log" 2> "logs\$tag.err.log"
    }
  }
}
```

评估：

```powershell
python eval_all.py --pattern ".\checkpoint\stage1-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "results\stage1_loss_screen_k20.csv"
```

Stage 1 筛选规则：

- 先剔除 ADE 或 FDE 超过同场景 baseline `105%` 的配置。
- 对剩余配置，优先看 `MeanPenetration` 降幅，其次看 `ColRate_avg` 降幅，再看 `MeanColFrames_pct` 和 `NearColRate`。
- 进入 Stage 2 的 loss 数量固定为 3 个；若不足 3 个，则按 ADE/FDE 可接受范围内的碰撞指标排序补满。

### Stage 2：候选 Loss 的 `lambda_col` / `d_min` 网格

对 Stage 1 选出的 3 个 loss 做更细的超参扫描。推荐从目前经验较好的 `social_mask`, `ttc`, `hinge` 或 `gauss` 中产生候选，但实际以 Stage 1 结果为准。

第一轮固定 `d_min=0.2`，扫描：

```text
lambda_col = 0.03, 0.1, 0.3, 1.0, 3.0
```

第二轮使用第一轮中该 loss 的最佳 `lambda_col`，扫描：

```text
d_min = 0.15, 0.2, 0.3, 0.5
```

命令模板：

```powershell
$scene="eth"
$lossName="social_mask"
$lambda="1.0"
$dmin="0.2"
$tag="stage2-$scene-$lossName-lam$($lambda.Replace('.','p'))-d$($dmin.Replace('.','p'))-rep0"

python train.py --dataset $scene --tag $tag --collision_loss $lossName --lambda_col $lambda --d_min $dmin --d_group 0.5 --mask_weight 0.1 --base_loss hinge --num_epochs 250 --lr 0.01 --use_lrschd --lr_sh_rate 150 1> "logs\$tag.out.log" 2> "logs\$tag.err.log"
```

评估：

```powershell
python eval_all.py --pattern ".\checkpoint\stage2-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "results\stage2_hparam_grid_k20.csv"
```

Stage 2 输出：

- 每个候选 loss 选出 1 个最佳配置。
- 最多保留 3 个配置进入 Stage 3。
- 排序规则仍为：ADE/FDE 非劣优先，然后 `MeanPenetration`, `ColRate_avg`, `MeanColFrames_pct`。

### Stage 3：受控专属超参微调

只对 Stage 2 保留下来的前 2 个 loss family 做小范围专属参数扫描。Stage 3 的硬上限为 `16` 个训练 run：

```text
2 scenes x 2 loss families x 4 configs = 16 runs
```

如果 Stage 2 已经出现非常明确的第一名，可以只对第一名 loss family 做 Stage 3，此时最多 `8` 个训练 run。

`analytic`：

```text
analytic_beta = 5, 10, 20
```

`ttc`：

```text
(ttc_threshold, ttc_beta) =
(1.0, 5.0),
(2.0, 5.0),
(3.0, 5.0),
(2.0, 10.0)
```

`social_mask`：

```text
(base_loss, d_group, mask_weight) =
(hinge, 0.5, 0.1),
(hinge, 0.7, 0.1),
(hinge, 0.5, 0.25),
(ttc, 0.5, 0.1)
```

`ecp`：

```text
ecp_k = 5, 10, 20
```

`hinge/exp/inv/gauss`：

```text
不再做专属参数扫描，只使用 Stage 2 中已经选出的最佳 lambda_col 和 d_min。
```

评估：

```powershell
python eval_all.py --pattern ".\checkpoint\stage3-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "results\stage3_special_hparams_k20.csv"
```

Stage 3 输出：

- 固定选出 2 个最终 collision-aware 配置。
- 如果两个配置 collision 指标接近，优先选择 ADE/FDE 更接近 baseline 的配置。
- 若 `analytic` 导致 ColRate 上升，即使 ADE/FDE 更好，也不进入最终主实验。

### Stage 4：最终 5 场景 × 1 次训练实验

最终比较对象：

- baseline：`collision_loss none`
- candidate A：Stage 3 最佳配置
- candidate B：Stage 3 次佳配置

每个对象在 5 个场景上训练 1 次：

```text
5 scenes x 1 rep x 3 methods = 15 runs
```

baseline 全场景训练模板：

```powershell
$scenes=@("eth","hotel","univ","zara1","zara2")
$rep="rep0"

foreach ($scene in $scenes) {
  $tag="stage4-baseline-$scene-$rep"
  python train.py --dataset $scene --tag $tag --collision_loss none --lambda_col 0 --num_epochs 250 --lr 0.01 --use_lrschd --lr_sh_rate 150 1> "logs\$tag.out.log" 2> "logs\$tag.err.log"
}
```

候选配置模板，以 `social_mask` 为例：

```powershell
$scenes=@("eth","hotel","univ","zara1","zara2")
$rep="rep0"

foreach ($scene in $scenes) {
  $tag="stage4-socialmask-lam1p0-d0p2-$scene-$rep"
  python train.py --dataset $scene --tag $tag --collision_loss social_mask --lambda_col 1.0 --d_min 0.2 --d_group 0.5 --mask_weight 0.1 --base_loss hinge --num_epochs 250 --lr 0.01 --use_lrschd --lr_sh_rate 150 1> "logs\$tag.out.log" 2> "logs\$tag.err.log"
}
```

Stage 4 并行启动模板：

```powershell
$MaxParallel=3
$ThreadsPerRun=4
$env:OMP_NUM_THREADS="$ThreadsPerRun"
$env:MKL_NUM_THREADS="$ThreadsPerRun"
$env:OPENBLAS_NUM_THREADS="$ThreadsPerRun"
$env:NUMEXPR_NUM_THREADS="$ThreadsPerRun"
$env:KMP_DUPLICATE_LIB_OK="TRUE"

$scenes=@("eth","hotel","univ","zara1","zara2")
$rep="rep0"
$jobs=@()

foreach ($scene in $scenes) {
  $tag="stage4-baseline-$scene-$rep"
  $jobs += [pscustomobject]@{
    Tag=$tag
    Args=@("train.py","--dataset",$scene,"--tag",$tag,"--collision_loss","none","--lambda_col","0","--num_epochs","250","--lr","0.01","--use_lrschd","--lr_sh_rate","150")
  }
}

foreach ($scene in $scenes) {
  $tag="stage4-socialmask-lam1p0-d0p2-$scene-$rep"
  $jobs += [pscustomobject]@{
    Tag=$tag
    Args=@("train.py","--dataset",$scene,"--tag",$tag,"--collision_loss","social_mask","--lambda_col","1.0","--d_min","0.2","--d_group","0.5","--mask_weight","0.1","--base_loss","hinge","--num_epochs","250","--lr","0.01","--use_lrschd","--lr_sh_rate","150")
  }
}

# Candidate B 按 Stage 3 最终参数仿照上面的 block 添加。

$running=@()
foreach ($job in $jobs) {
  while (@($running | Where-Object { -not $_.HasExited }).Count -ge $MaxParallel) {
    Start-Sleep -Seconds 30
    $running = @($running | Where-Object { -not $_.HasExited })
  }
  Write-Host "[start] $($job.Tag)"
  $p = Start-Process -FilePath "python" -ArgumentList $job.Args -WorkingDirectory (Get-Location).Path -RedirectStandardOutput "logs\$($job.Tag).out.log" -RedirectStandardError "logs\$($job.Tag).err.log" -WindowStyle Hidden -PassThru
  $running += $p
}

$running | Wait-Process
Write-Host "[done] all Stage 4 training jobs finished"
```

主评估：

```powershell
python eval_all.py --pattern ".\checkpoint\stage4-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "results\stage4_final_k20.csv"
```

稳健性评估：

```powershell
python eval_all.py --pattern ".\checkpoint\stage4-*" --ksteps 100 --d_col 0.2 --dt 0.4 --output "results\stage4_final_k100.csv"
```

## 5. 结果保存规范

每个训练 run 必须产生：

- `checkpoint\<tag>\val_best.pth`
- `checkpoint\<tag>\args.pkl`
- `checkpoint\<tag>\metrics.pkl`
- `checkpoint\<tag>\constant_metrics.pkl`
- `logs\<tag>.out.log`
- `logs\<tag>.err.log`

每个阶段必须产生：

- `results\stage0_baseline_k20.csv`
- `results\stage1_loss_screen_k20.csv`
- `results\stage2_hparam_grid_k20.csv`
- `results\stage3_special_hparams_k20.csv`
- `results\stage4_final_k20.csv`
- `results\stage4_final_k100.csv`

建议额外维护一个人工汇总表：

```text
results\selected_configs.md
```

内容包括：

- 进入 Stage 2 的 3 个 loss 及原因
- 进入 Stage 3 的配置及原因
- 最终 Stage 4 的 candidate A/B 完整命令参数
- 被淘汰配置的主要问题，如 ADE/FDE 明显下降、ColRate 上升、训练不稳定等

## 6. 指标解释与最终报告格式

主指标：

- `ADE`：越低越好，必须不明显差于 baseline。
- `FDE`：越低越好，必须不明显差于 baseline。
- `ColRate_avg`：K 个样本平均碰撞率，越低越好。
- `MeanPenetration`：平均渗透深度，越低越好。
- `MeanColFrames_pct`：碰撞帧占比，越低越好。

辅助指标：

- `MaxPenetration`：最严重碰撞深度。
- `NearColRate`：最小距离落在 `[0.2m, 0.5m)` 的近碰撞比例。
- `MinDist_mean/median/p5/p10/p25`：最小 pairwise 距离分布，越大越安全。
- `MinTTC/MeanTTC`：碰撞倒计时，越大越安全。
- `ColProb_avg/ColProb_max`：解析碰撞概率，主要用于分析预测分布风险。

最终报告表建议按如下格式组织：

| Scene | Method | Rep | ADE | FDE | ColRate_avg | MeanPenetration | MeanColFrames_pct | NearColRate | MinDist_p5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eth | baseline | 0 | | | | | | | |
| eth | candidate A | 0 | | | | | | | |

最终结论必须同时回答：

- baseline 在本环境下的 ADE/FDE 是多少，和论文差距多大。
- 哪些 loss 在 ADE/FDE 上保持非劣。
- 哪些 loss 在碰撞风险上明显优于 self-trained baseline。
- 碰撞风险改善主要体现在哪些指标上。
- 是否存在 trade-off，例如 ADE 稍升但 penetration 大幅下降。

## 7. 当前已知风险

- 当前 `train.py` 没有 `--seed`，本计划只跑 `rep0`，因此不能做随机种子显著性检验。正式论文级实验前建议补充 seed 参数并扩展为多 seed。
- CPU 训练耗时较长，Stage 1 和 Stage 2 可以先只跑 ETH/UNIV，确认趋势后再扩展。
- 并行训练默认 `MaxParallel=3`，如果发现单个 run 明显变慢或系统卡顿，优先把 `MaxParallel` 降到 `2`；如果 CPU 长时间空闲，再升到 `4`。
- `analytic` loss 之前出现过碰撞率上升，后续应重点观察是否存在 sigma 被压缩导致样本更集中的问题。
- `ecp` 的函数内部有 `beta`，但当前 CLI 没有暴露该参数，因此本轮只扫 `ecp_k`。
- 所有最终比较必须使用同一 scheduler，不允许把无 scheduler 的历史结果混入最终表格。
