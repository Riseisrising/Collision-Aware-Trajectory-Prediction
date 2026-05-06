# Final Report Asset Summary

Generated assets for `report/main.tex`.

## Input Validation
- Proposal PDF, TA feedback, project description PDF: found.
- Dataset-wise method summary rows: 8.
- Dataset-wise selected model rows: 40.
- Local global summary rows: 9.
- Colab K100 methods: 9.

## Main Claims
- ecp: ADE ratio 0.999, FDE ratio 0.999, ColRate reduction 8.41%, MeanPen reduction 6.76%, MinDist-p10 improvement 2.39%.
- hinge: ADE ratio 0.998, FDE ratio 0.998, ColRate reduction 7.90%, MeanPen reduction 8.09%, MinDist-p10 improvement 3.02%.
- analytic: ADE ratio 0.984, FDE ratio 0.980, ColRate reduction 7.33%, MeanPen reduction 6.93%, MinDist-p10 improvement 2.43%.
- gauss: ADE ratio 0.990, FDE ratio 0.992, ColRate reduction 6.72%, MeanPen reduction 7.18%, MinDist-p10 improvement 2.50%.
- ttc: ADE ratio 0.977, FDE ratio 0.966, ColRate reduction -1.32%, MeanPen reduction -0.37%, MinDist-p10 improvement 1.48%.

## Generated Tables
- `tables/loss_design_table.tex`
- `tables/main_datasetwise_table.tex`
- `tables/global_vs_datasetwise_table.tex`
- `tables/colab_k100_table.tex`
- `tables/per_dataset_best_table.tex`

## Generated Figures
- `figures/method_overview.png`
- `figures/accuracy_safety_tradeoff.png`
- `figures/collision_metric_bars.png`
- `figures/colrate_by_dataset_clean.png`
- `figures/mindist_p10_by_dataset_clean.png`
- `figures/dataset_method_colrate_heatmap.png`
- `figures/datasetwise_selection_sources.png`
- `figures/k20_k100_colrate_sensitivity.png`
- `figures/trajectory_case_1_hotel_ecp.png`
- `figures/trajectory_case_2_zara2_hinge.png`
- `figures/trajectory_case_3_hotel_gauss.png`
