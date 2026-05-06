# Full-Score-Oriented Improvements for the Collision-Aware Trajectory Prediction Report

This document summarizes how to strengthen our final report after reviewing the previous full-score CS 7643 report `Brain-to-Text` and comparing it against our current collision-aware Social-STGCNN report. The goal is not to copy the other project, but to adopt the habits that made it convincing: clear contribution framing, traceable experiments, detailed analysis, strong visual evidence, and enough methodological detail for a peer to reproduce the work.

## 1. Executive Summary

Our current report already has a solid core story:

- We responded to TA feedback by moving away from a redundant GAT-vs-Social-STGCNN comparison.
- We fixed Social-STGCNN as the backbone and studied collision-aware loss design.
- We evaluated eight collision losses with ADE/FDE plus collision-risk metrics.
- We found that ECP, hinge, analytic, and Gaussian losses can reduce predicted collision risk while preserving ADE/FDE, while TTC is a useful negative result.

To make the report closer to a full-score submission, the biggest improvements are:

1. Use the official course CV-style template rather than a custom LaTeX layout.
2. Add a team contribution table, since the project description explicitly requires it.
3. Add stronger ablation and diagnostic analysis explaining why some losses work and others fail.
4. Add more complete dataset and metric definitions, including ground-truth collision context.
5. Add training curves and hyperparameter-search evidence, preferably in an appendix or supplement.
6. Improve qualitative case studies with clearer annotations and success/failure examples.
7. Make every major claim traceable to a table, figure, CSV file, or controlled comparison.

If time is limited, prioritize items 1-5. They directly map to the rubric and are likely to matter more than adding more marginal experiments.

## 2. What the Full-Score Reference Does Well

The Brain-to-Text report has several high-scoring patterns worth emulating.

### 2.1 Clear, Layered Problem Framing

The reference report starts from a human-motivated problem, then narrows into a concrete technical task. It does not assume the reader already cares about the benchmark. It answers:

- What is the real-world problem?
- What is the current baseline?
- What limitation remains?
- What exactly does the project change?

For our report, we should make the motivation equally concrete:

- Pedestrian trajectory predictors are used as risk signals for navigation and planning.
- ADE/FDE can look good even when sampled futures contain physically implausible overlaps.
- Real pedestrian futures rarely contain body-overlap collisions, so collision risk is a meaningful plausibility dimension.
- Our contribution is not a new backbone; it is an objective-design study for Social-STGCNN.

### 2.2 Multiple Levels of Experimental Evidence

The reference report combines:

- Main quantitative results.
- Architecture experiments.
- Data augmentation experiments.
- Ablation studies.
- Hyperparameter tuning tables.
- Representative qualitative examples.
- Training and validation curves.
- Error analysis in the appendix.

Our report has strong main tables but should add more diagnostic evidence. A full-score version should show not only that a loss improved collision metrics, but also why we believe it improved them.

### 2.3 Appendix as Evidence Storage

The reference report uses the main pages for the core story and the appendix for detailed equations, additional plots, sample outputs, and tuning tables. This is a good pattern for us.

The course says the final write-up should be 4-6 pages, and supplementary material is not guaranteed to be graded. Therefore:

- Keep all essential claims in the main 6 pages.
- Put extra training curves, full per-dataset tables, additional trajectory examples, and implementation details after the main report as an appendix or in the supplementary zip.
- Do not rely on appendix-only evidence for the central claim.

### 2.4 Concrete Sample-Level Analysis

The reference report includes good and poor examples, not just aggregate metrics. This makes the reader trust that the authors inspected the model behavior.

For our project, the analogous improvement is:

- Show at least one success case for ECP or hinge.
- Show one failure case, especially for TTC or a dense UNIV scene.
- Annotate minimum pairwise distance and collision frames directly on the plot.
- Explain whether the collision-aware loss preserves the direction of the ground-truth future or simply pushes agents apart.

## 3. Rubric-Mapped Improvement Plan

## 3.1 Introduction / Background / Motivation

### Current Strength

The current report clearly explains the ADE/FDE limitation and states that we refined the proposal based on TA feedback.

### Recommended Improvements

Add a short, plain-language paragraph answering "Who cares?" more directly:

> A robot or autonomous vehicle using a trajectory predictor does not only need the average future position; it needs to know whether a predicted future is physically plausible and safe. A forecast that places two pedestrians inside each other is not just inaccurate, but unusable as a planning signal.

Add one sentence clarifying what success means:

> We define success as maintaining ADE/FDE within roughly 5% of the same-training baseline while reducing collision rate, penetration depth, and low-percentile minimum-distance risk.

Add an explicit contribution list:

1. We implement eight collision-aware losses for Social-STGCNN.
2. We introduce and report collision-specific evaluation metrics beyond ADE/FDE.
3. We run controlled same-backbone experiments under global and dataset-wise tuning.
4. We analyze when collision-aware objectives help and when they fail.

Why this matters for grading:

- It directly answers "What did you try to do?"
- It makes the contribution distinct from Social-BiGAT and from the original proposal.
- It reduces the risk that a grader thinks we are claiming a new state-of-the-art model.

## 3.2 Data Description

### Current Gap

The report names ETH/UCY but does not provide enough dataset detail for the "Datasheets for Datasets" part of the rubric.

### Recommended Additions

Add a compact dataset paragraph or table:

| Dataset | Scene Type | Why It Matters | Collision-Relevant Note |
|---|---|---|---|
| ETH | outdoor pedestrian scene | moderate interactions | useful for clean separation cases |
| Hotel | outdoor hotel walkway | structured pedestrian motion | often has low ground-truth collision risk |
| Univ | crowded university scene | dense interactions | raw collision rate is high, so excess collision matters |
| Zara1 | shopping street | crossing paths | tests social avoidance under moderate density |
| Zara2 | shopping street | varied pedestrian flow | useful for tail-risk minimum-distance analysis |

Also add:

- Observation length: 8 frames.
- Prediction length: 12 frames.
- Coordinate representation: 2D pedestrian positions / relative displacements.
- Evaluation protocol: K=20 stochastic samples.
- Collision threshold: 0.2m, with a limitation that body-size calibration is approximate.

Why this matters:

- The rubric explicitly asks for important dataset details.
- It helps justify why UNIV behaves differently from Hotel or ETH.

## 3.3 Approach and Method Details

### Current Strength

The report already states that Social-STGCNN is fixed and that we add `L_NLL + lambda L_collision`.

### Recommended Improvements

Add one compact mathematical block defining the most important losses. We do not need all implementation details, but we should show enough that the reader understands what was actually changed.

Suggested grouping:

- Distance-barrier losses:
  - Hinge: penalizes `max(0, d_min - ||x_i - x_j||)`.
  - Gaussian: smoothly penalizes close pair distances.
  - Exponential and inverse: stronger potentials near zero distance.
- Probabilistic losses:
  - ECP: estimates collision probability from samples.
  - Analytic: approximates `P(||Delta|| < d_col)` from the predicted Gaussian pairwise delta.
- Dynamic / semantic losses:
  - TTC: penalizes low time-to-collision only for approaching pairs.
  - Social mask: downweights likely group members using ground-truth proximity during training.

Add a short explanation of learned vs non-learned components:

- Learned: Social-STGCNN parameters.
- Non-learned: collision metric computation, thresholding, validation selection rule.
- Training-time supervision only: social mask uses ground-truth grouping information.

Why this matters:

- The rubric asks what parts of the model are learned and what parts are not.
- It helps distinguish "training loss" from "post-processing"; this is especially important because we decided not to include `pp_2x`.

## 3.4 Experiments and Results

### Current Strength

The current report has a strong main table and multiple figures. It already reports that ECP, hinge, analytic, and Gaussian losses are the strongest.

### Recommended Improvements

Add a clearer experiment roadmap table:

| Study | Purpose | Scale | Used for Final Claim? |
|---|---|---:|---|
| Baseline reproduction | Establish same-code baseline | 5 full runs | yes |
| Global UNIV tuning | Choose one config per loss | 40 full runs | secondary comparison |
| Dataset-wise tuning | Tune loss per dataset | 120 short + up to 12 full confirmations | main result |
| Colab K20/K100 | Sampling sensitivity / independent reproduction | external environment | robustness discussion |

Add an "accuracy constraint" explanation:

- We do not select the lowest collision model blindly.
- A model must keep ADE/FDE close to baseline.
- This avoids rewarding a model that reduces collisions by making unrealistic predictions far from the ground truth.

Add a "selection fairness" paragraph:

- Baseline and collision-aware models share optimizer, epochs, scheduler, architecture, seed, and K.
- Loss-specific hyperparameters are selected on validation, not test.
- Final test metrics are reported only after selection.

Why this matters:

- It directly addresses experimental design quality.
- It makes the comparison feel controlled and fair.

## 3.5 Qualitative Results

### Current Strength

The report includes three trajectory case-study figures.

### Recommended Improvements

Make the qualitative plots more diagnostic:

- Add text labels directly inside each plot:
  - `baseline min dist = ...`
  - `collision-aware min dist = ...`
  - `GT min dist = ...`
- Use a small marker or circle to highlight the closest approach point.
- Show one success and one failure instead of only successful examples.
- Use consistent axis scaling so distances are visually comparable.
- Include a short caption explaining the behavioral difference.

Recommended case-study set:

1. ECP or hinge success case on Hotel or ETH.
2. Hinge or Gaussian success case on Zara2.
3. TTC failure case or UNIV dense-scene caveat.

Why this matters:

- The reference report includes representative good and bad outputs.
- A grader can see that we inspected model behavior beyond table averages.

## 3.6 Failure Analysis

### Current Gap

The report mentions TTC failure, but the analysis could be deeper.

### Recommended Additions

Add a subsection called "Failure Modes":

- TTC can improve ADE/FDE but worsen collision metrics because relative velocity alone does not ensure spatial separation under sampled uncertainty.
- Social mask may underperform because ground-truth close pairs are not always true social groups; proximity is an imperfect proxy.
- UNIV has high density, so a raw collision threshold may classify legitimate dense walking patterns as risk.
- K=100 can reveal rare unsafe samples that K=20 does not emphasize.

Add one figure or table:

- A bar chart of collision reduction by loss with TTC highlighted in red.
- Or a small table comparing K=20 and K=100 for the same losses.

Why this matters:

- The rubric says failure is acceptable if we explain why with evidence.
- A full-score report should not read as if every method worked.

## 3.7 Training Dynamics and Overfitting

### Current Gap

The current report does not show training or validation curves. The full-score reference includes many training/validation curves in the appendix.

### Recommended Additions

Add appendix figures:

- Baseline train/validation NLL curve.
- ECP train/validation curve.
- Hinge train/validation curve.
- TTC train/validation curve.
- Optional: ADE/FDE validation curves if available.

Analyze:

- Did the collision losses destabilize optimization?
- Did any loss overfit validation collision metrics?
- Did the learning-rate scheduler produce a visible change after epoch 150?
- Did short 40-epoch tuning correlate with full 250-epoch results?

If complete curves are not available, reconstruct as much as possible from logs and clearly label the limitation.

Why this matters:

- The rubric explicitly asks whether the model overfit and how hyperparameters affected performance.
- It improves credibility that the training pipeline was monitored, not just final CSVs.

## 3.8 Hyperparameter Search Evidence

### Current Strength

We have real search artifacts: global 40-run tuning, dataset-wise 120 short runs, and full confirmations.

### Recommended Improvements

Add an appendix table showing the actual search grid:

| Loss | Lambda Values | Distance Thresholds | Extra Parameters |
|---|---|---|---|
| hinge | 0.03, 0.1, 0.3 | 0.2, 0.3 | none |
| ecp | 0.03, 0.1, 0.3 | 0.2, 0.3 | `ecp_k=10` |
| analytic | 0.03, 0.1, 0.3 | 0.2, 0.3 | `analytic_beta=10` |
| ttc | 0.03, 0.1 | 0.2 | `ttc_threshold=1.0/2.0`, `ttc_beta=5` |
| social_mask | 0.03, 0.1 | 0.2, 0.3 | `d_group=0.5`, `mask_weight=0.1` |

Add a small table of selected configurations per loss or per dataset.

Add a figure:

- Hyperparameter response plot for UNIV:
  - x-axis: lambda.
  - y-axis: collision rate or mean penetration.
  - color: ADE ratio.

Why this matters:

- It shows the hyperparameters were chosen systematically.
- It prevents the report from looking like cherry-picked final numbers.

## 3.9 Statistical Confidence

### Current Limitation

Our main experiments use one seed. This is acceptable if disclosed, but it weakens claims of significance.

### Best Improvement

Run a small multi-seed confirmation for the top 2-3 losses only:

- Baseline, ECP, hinge, analytic.
- One or two representative datasets: Hotel, Zara2, maybe UNIV.
- Seeds: 0, 1, 2.
- K=20 only.

If time is limited, do not rerun the entire grid. A focused multi-seed check is enough to support the main claim.

Report:

- Mean and standard deviation of ADE/FDE.
- Mean and standard deviation of ColRate and MeanPenetration.
- Whether the direction of improvement is consistent.

Why this matters:

- It upgrades the claim from "single-run observation" to "more likely robust trend."
- It is one of the most convincing additions for a grader.

## 3.10 Reproducibility and Code References

### Current Strength

We already packaged code, results, and report assets.

### Recommended Improvements

Add a reproducibility paragraph:

- Git commit or final package name.
- Main scripts:
  - `collision_losses.py`
  - `metrics.py`
  - `run_local_cuda_40_k20.py`
  - `run_local_datasetwise_tuning_k20.py`
  - `generate_final_report_assets.py`
- Hardware:
  - Local RTX 5070 Ti / CUDA PyTorch.
  - Colab A100 reproduction.
- Runtime:
  - Approximate training budget and number of full/short runs.

Add a short "How to reproduce main table" note in supplementary material:

```bash
python generate_final_report_assets.py
```

or, if training is required:

```bash
python run_local_datasetwise_tuning_k20.py
python generate_final_report_assets.py
```

Why this matters:

- The rubric asks to mention code repositories and resources used.
- Reproducibility makes the project look complete and professional.

## 4. Concrete Changes to the Current Report

## 4.1 Must-Fix Before Submission

These are the highest-priority items.

### Use the Official Template

The project description explicitly says to use the provided CV-style LaTeX template. Our current `main.tex` uses a custom `article` class with custom geometry. This is risky.

Action:

- Migrate the content into the official Overleaf template or a faithful local version of it.
- Keep the main body within 4-6 pages.
- Put references and team contributions after the main content, since they do not count toward the page limit.

### Add Team Contributions

The project description says the report must include a table with one row per team member.

Action:

- Add a table after references or in a non-counted section.
- Make each contribution technical, not only report writing.

Example:

| Member | Contributions |
|---|---|
| Member A | Implemented collision losses, analytic collision probability, and training dispatch. |
| Member B | Designed metrics, generated visualizations, and analyzed per-dataset results. |
| Member C | Ran Colab/local experiments, managed checkpoints, and validated reproducibility. |
| Member D | Wrote report sections, related work, and qualitative case-study analysis. |

### Add Dataset Details

Add a compact table or paragraph describing ETH/UCY scenes, observation/prediction lengths, and why UNIV is special.

### Add a Failure/Limitations Section with Evidence

Keep the TTC negative result, but explain it more concretely and visually.

### Cite the Social-STGCNN Baseline and TA-Relevant Prior Work Clearly

Make sure Social-STGCNN, Social-BiGAT, Social-GAN, Social-LSTM, and ETH/UCY are cited in the text. State clearly that we build on Social-STGCNN rather than reimplementing the entire field.

## 4.2 High-Impact Additions If We Have 1-2 More Days

### Add Training Curves

Generate appendix plots:

- Train loss vs epoch.
- Validation ADE/FDE vs epoch.
- Validation collision rate vs epoch if logs allow it.

### Add Hyperparameter Search Visualization

Use existing CSVs to show:

- UNIV global tuning grid.
- Dataset-wise selection source counts.
- Short-vs-full confirmation consistency.

### Add Better Qualitative Figures

Update trajectory cases with:

- Closest approach markers.
- Min-distance annotations.
- A TTC failure example.

### Add Ground-Truth Collision Context

For each dataset, report:

- Baseline predicted collision rate.
- Ground-truth collision rate.
- Excess collision rate.

This is especially important for UNIV.

## 4.3 Optional Additions If Time Allows

### Small Multi-Seed Confirmation

Run seeds 1 and 2 for:

- Baseline
- ECP
- Hinge
- Analytic

on one or two datasets. This would greatly strengthen the robustness claim.

### Threshold Sensitivity

Evaluate collision metrics at multiple thresholds:

- 0.15m
- 0.20m
- 0.30m

This would show whether results depend too heavily on the chosen 0.2m threshold.

### K Sensitivity Table

Add a cleaner K=20 vs K=100 comparison for the same checkpoints where possible.

### Statistical Test or Bootstrap Confidence Intervals

Use per-sequence metrics to bootstrap confidence intervals for:

- ColRate reduction.
- MeanPenetration reduction.
- ADE/FDE ratio.

This is optional, but it would make the quantitative claims much more rigorous.

## 5. Suggested Revised Report Structure

The final report should stay within 4-6 main pages. A strong version could be organized like this:

1. **Abstract**
   - One-sentence problem.
   - One-sentence method.
   - One-sentence main result.
   - One-sentence limitation or negative result.

2. **Introduction**
   - Why ADE/FDE are insufficient.
   - TA-feedback-driven reframing.
   - Contributions list.

3. **Related Work**
   - Social-LSTM, Social-GAN, Social-BiGAT, Social-STGCNN.
   - Emphasize that our work is objective design, not a new backbone.

4. **Method**
   - Social-STGCNN baseline.
   - Collision loss formulation.
   - Loss families.
   - Metrics.

5. **Experiments**
   - Dataset details.
   - Training setup.
   - Tuning protocol.
   - Fairness constraints.

6. **Results and Analysis**
   - Main quantitative table.
   - Accuracy-safety tradeoff figure.
   - Per-dataset figure.
   - Failure analysis.

7. **Qualitative Cases**
   - 2-3 annotated trajectory examples.

8. **Limitations and Conclusion**
   - Single seed, threshold sensitivity, K sensitivity, social-mask caveat.
   - Final takeaway.

9. **References**
   - Not counted toward page limit.

10. **Team Contributions**
   - Required.
   - Not counted toward page limit.

11. **Appendix / Supplement**
   - Training curves.
   - Full hyperparameter grid.
   - Additional cases.
   - Reproducibility notes.

## 6. Suggested Additional Figures and Tables

## 6.1 Main Paper Figures

Keep:

- Method overview.
- Accuracy-safety tradeoff.
- Collision metric bars.
- Per-dataset collision / MinDist-p10 figure.
- Qualitative cases.

Improve:

- Make axis labels larger.
- Use consistent colors for baseline vs collision-aware losses.
- Highlight positive losses and TTC failure.
- Add direct annotations for important numbers.

## 6.2 Appendix Figures

Add:

- Training curves for baseline, ECP, hinge, TTC.
- Hyperparameter response curves.
- Full per-dataset heatmap.
- Additional qualitative success/failure cases.

## 6.3 Main Paper Tables

Keep:

- Loss design summary.
- Main method summary.
- Global vs dataset-wise comparison.

Add or revise:

- Dataset details table.
- Experiment roadmap table.
- Team contribution table.

## 7. Stronger Wording for the Main Claim

Avoid overclaiming:

> Our model is safer than all prior trajectory-prediction methods.

Use controlled, defensible wording:

> Under a fixed Social-STGCNN backbone and matched training protocol, several collision-aware losses reduce sampled collision risk while preserving ADE/FDE relative to our same-configuration baseline.

Avoid:

> Real pedestrians never collide.

Use:

> Real pedestrian trajectories rarely contain body-overlap-like collisions, so predicted overlaps are a useful proxy for physical implausibility. Dense scenes can contain small annotated distances, so we also report penetration and excess collision metrics rather than relying only on raw collision rate.

Avoid:

> TTC failed.

Use:

> TTC is an informative negative result: relative-velocity cues alone improved ADE/FDE but did not reliably improve sampled spatial safety, suggesting that collision-aware objectives should directly control spatial margins or collision probabilities.

## 8. Report Polishing Checklist

Before submission, check:

- The PDF uses the official course template.
- The main content is 4-6 pages.
- References are cited in the text and not just listed.
- Team contribution table is included.
- TA feedback is explicitly addressed.
- Every major result is tied to a table or figure.
- Dataset details are sufficient.
- Training setup is reproducible.
- Hyperparameter choices are justified.
- Limitations are honest but not self-defeating.
- Figures are readable when printed.
- Tables are not too tiny.
- Captions explain the takeaway, not just the plotted variables.
- The final zip includes code, CSVs, figures, report source, and instructions.

## 9. Highest-ROI Action Plan

If we only have a short time window, do this:

1. Migrate to the official template.
2. Add the required team contribution table.
3. Add a dataset details table.
4. Add an experiment roadmap table.
5. Strengthen TTC / UNIV failure analysis.
6. Add min-distance annotations to qualitative figures.
7. Add appendix hyperparameter grid and training curves if logs permit.
8. Update the final package and README so teammates and graders can reproduce the main results.

If we have one extra experiment window, do this:

1. Run 2 additional seeds for baseline, ECP, hinge, and analytic on Hotel and Zara2.
2. Add mean/std or confidence intervals for the core metrics.
3. Mention that the full grid remains single-seed, but the top-loss confirmation supports the trend.

## 10. Bottom Line

The current report is already plausible and coherent. To push it toward full-score quality, we should make it more visibly rigorous: official formatting, required team contributions, stronger dataset documentation, clearer ablation evidence, training dynamics, and sample-level success/failure analysis. The key is to make the grader feel that every design decision was controlled, every claim was supported by data, and every limitation was understood rather than hidden.
