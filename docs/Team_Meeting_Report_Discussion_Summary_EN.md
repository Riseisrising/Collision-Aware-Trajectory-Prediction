# Collision-Aware Trajectory Prediction: Meeting Discussion Summary

Meeting goal: align the team on the final report narrative, experimental evidence, figure interpretation, limitations, and remaining submission tasks.

## 1. One-Sentence Story

Our final contribution is **not** a new comparison between Social-STGCNN, GAT, and Social-BiGAT. Instead, we keep the **Social-STGCNN backbone fixed** and study:

> Can collision-aware losses reduce predicted collision risk without significantly hurting ADE/FDE?

Current answer:

> Yes, for several losses. ECP, hinge, analytic, and Gaussian collision losses preserve ADE/FDE under the same Social-STGCNN setup while reducing collision-risk metrics. TTC is an important negative result: it improves ADE/FDE but worsens aggregate collision metrics, showing that ADE/FDE alone are not sufficient safety metrics.

## 2. Why We Reframed The Project

The TA feedback pointed out that:

- The original Social-STGCNN paper already compares against GAT-style methods, including Social-BiGAT.
- If we simply repeat a GAT vs. Social-STGCNN comparison, the contribution is unclear.
- Social-BiGAT and related GAT-based methods do not explicitly use collision-avoidance objectives.

Therefore, the report should clearly say:

- We are not claiming a new SOTA architecture.
- Our contribution is **objective design** on top of Social-STGCNN.
- The central evaluation is the **accuracy-safety tradeoff**, not a generic model leaderboard.

## 3. Method Summary

Backbone and training setup are fixed:

- Social-STGCNN
- 8 observed steps / 12 predicted steps
- Gaussian relative-displacement output
- 250 epochs
- SGD, learning rate 0.01
- StepLR, `lr_sh_rate=150`
- seed = 0
- K=20 as the main evaluation setting

Training objective:

```text
L = L_NLL + lambda * L_collision
```

We evaluate 8 collision-aware losses:

| Loss | Type | Intuition |
|---|---|---|
| hinge | distance barrier | Quadratic penalty when distance is below `d_min` |
| exp | distance barrier | Smooth exponential repulsion |
| inv | distance barrier | Inverse-distance repulsion |
| gauss | distance barrier | Gaussian potential for close pairs |
| ecp | probabilistic | Monte Carlo expected collision probability |
| analytic | probabilistic | Analytic approximation from Gaussian output |
| ttc | dynamic | Penalize low time-to-collision for approaching pairs |
| social_mask | semantic | Downweight GT-close pairs that may be legitimate groups |

## 4. Experiment Design

We have three sources of results:

| Experiment | Role | Used as main evidence? |
|---|---|---|
| Local global 40-run K20 | Tune one config per loss on UNIV, then evaluate all 5 scenes | Supporting evidence |
| Local dataset-wise tuning K20 | Tune each loss × dataset separately; final conclusions use full 250-epoch models | Main result |
| Colab K20/K100 | Independent reproduction and sampling-budget sensitivity | Robustness / limitation discussion |

Main result source:

- Dataset-wise full 250-epoch K=20 experiments.
- 120 short 40-epoch runs were used only for screening.
- Up to 12 full 250-epoch confirmation runs were used.
- Final report conclusions use only full-checkpoint test results.

## 5. Core Quantitative Results

Main table from `datasetwise_method_summary_k20.csv`:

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

Recommended talking points:

- **ECP**: largest collision-rate reduction.
- **Hinge**: strongest penetration reduction and best MinDist-p10 improvement.
- **Analytic**: attractive because it improves both ADE/FDE and collision metrics without sampling inside the loss.
- **Gaussian**: stable smooth repulsion baseline.
- **TTC**: important negative result; a plausible safety signal does not automatically improve collision-risk metrics.

## 6. Figure Walkthrough

Suggested order for explaining the report figures:

1. **Method overview**
   - Backbone is unchanged.
   - We add an auxiliary collision-aware loss branch on top of the predicted future distribution.

2. **Accuracy-safety tradeoff scatter**
   - x-axis: ADE ratio.
   - y-axis: collision-rate reduction.
   - Good methods stay near ADE ratio 1.0 while achieving positive collision reduction.

3. **Collision metric bars**
   - Shows ColRate, penetration, and MinDist-p10 improvements.
   - ECP / hinge / analytic / gauss are the strongest positive examples.

4. **Per-dataset plots**
   - Scene differences are large.
   - UNIV is dense and collision-heavy, so raw collision rate should be interpreted with GT collision and excess collision context.

5. **Dataset-method heatmap**
   - No single loss dominates every dataset.
   - However, the same family of losses repeatedly performs well.

6. **K20 vs. K100 sensitivity**
   - K=100 samples more rare unsafe futures.
   - This exposes remaining tail-risk sensitivity.

7. **Trajectory case studies**
   - Most intuitive qualitative evidence.
   - Baseline sampled futures often overlap, while collision-aware samples are more separated.

## 7. Qualitative Case Studies

The report includes three examples where GT does not collide but baseline sampled futures often do:

| Case | Dataset / step | Method | ColRate | MeanPen | MinDist-p10 |
|---|---|---|---|---|---|
| 1 | Hotel step 243 | ECP | 0.60 -> 0.00 | 0.0362 -> 0.0000 | 0.082 -> 0.303 |
| 2 | Zara2 step 692 | Hinge | 0.80 -> 0.25 | 0.0500 -> 0.0162 | 0.023 -> 0.097 |
| 3 | Hotel step 183 | Gaussian | 0.70 -> 0.20 | 0.0408 -> 0.0135 | 0.076 -> 0.138 |

How to explain them:

- We are not claiming that the collision-aware losses completely fix every trajectory.
- The better statement is: they reduce the densest and least plausible overlapping samples while preserving the broad direction of motion.

## 8. Limitations To State Clearly

We should be explicit about these limitations:

- Single seed only.
- K=20 is the main setting; K=100 is only a sensitivity check.
- Collision threshold is fixed at 0.2m.
- Dataset-wise tuning was budget-constrained, not exhaustive.
- UNIV ground truth is dense, so raw collision rate alone can be misleading.
- `social_mask` uses GT information during training, so it should be interpreted differently from purely prediction-based losses.

Do not hide these. The project rubric values clear analysis and honest interpretation.

## 9. Discussion Questions For The Meeting

1. **Is the main claim conservative enough?**

   Recommended:

   > Several collision-aware losses preserve ADE/FDE while reducing collision-risk metrics under the same Social-STGCNN training setup.

   Avoid:

   > Our model outperforms Social-BiGAT or GAT SOTA.

2. **Should ECP and hinge be the two headline methods?**

   - ECP: largest collision-rate reduction.
   - Hinge: strongest penetration and MinDist-p10 improvements.

3. **Should we emphasize TTC as a negative result?**

   Recommended: yes.

   Reason: it strengthens the argument that we analyzed loss design, not just cherry-picked positive results.

4. **How should we describe K=100?**

   Recommended:

   > K=100 reveals remaining tail-risk sensitivity.

   Avoid saying that K=100 invalidates K=20.

5. **Do we need to reduce figures if the final template changes?**

   Current report is 6 pages.

   If the course template causes overflow, first remove or shrink:

   - K100 table
   - qualitative case figure
   - dataset-wise diagnostic figure

## 10. Suggested Division Of Work

| Task | Suggested owner | Content |
|---|---|---|
| Introduction / Related Work | 1 person | Explain the contribution shift after TA feedback |
| Method | 1 person | Explain the 8 losses and the training objective |
| Experiments | 1 person | Explain dataset-wise tuning, K20/K100, and metrics |
| Results / Discussion | 1-2 people | Explain main table, figures, TTC failure, and UNIV caveat |
| Final polish | 1 person | Check 6-page limit, references, figure numbers, and wording consistency |

## 11. Post-Meeting TODOs

- [ ] Confirm final claim wording.
- [ ] Confirm the final PDF stays within the 6-page limit.
- [ ] Check whether the course strictly requires the Overleaf template.
- [ ] If required, migrate the current `main.tex` into the official template.
- [ ] Make sure everyone uses the same explanation for limitations.
- [ ] Add one future-work sentence if space permits: multi-seed evaluation, K100-tail-aware loss, and body-size-aware collision thresholds.

## 12. File Locations

Final 6-page report:

```text
D:\Project\Collision-Aware-Trajectory-Prediction\report\main.pdf
```

Full handoff zip for teammates:

```text
D:\Project\team_handoff_code_results_report_20260501.zip
```

Report source:

```text
D:\Project\Collision-Aware-Trajectory-Prediction\report\main.tex
```

Meeting summary:

```text
D:\Project\Collision-Aware-Trajectory-Prediction\Team_Meeting_Report_Discussion_Summary_EN.md
```

