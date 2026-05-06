# Collision-Aware Trajectory Prediction: Full Improved Handoff Package

This handoff package contains the improved report, LaTeX source, code, datasets, experiment results, logs, and checkpoints for the collision-aware Social-STGCNN project.

## Main Report Files

- `report/main_fullscore_improved.pdf`: improved report PDF.
- `report/main_fullscore_improved.tex`: improved LaTeX source.
- `report/references.bib`: bibliography.
- `report/tables/`: LaTeX tables used by the report.
- `report/figures/`: all report figures, including qualitative trajectory cases and training curves.

## Core Code

- `train.py`: training entry point.
- `test.py`: evaluation entry point.
- `model.py`: Social-STGCNN model.
- `utils.py`: dataset and utility code.
- `collision_losses.py`: collision-aware loss implementations.
- `metrics.py`: ADE/FDE and collision-risk metrics.
- `run_local_cuda_40_k20.py`: local CUDA global UNIV-tuned K=20 experiment runner.
- `run_local_datasetwise_tuning_k20.py`: dataset-wise K=20 tuning runner.
- `generate_final_report_assets.py`: report table/figure generator.
- `generate_improved_report_assets.py`: additional improved-report asset generator.

## Data and Results

- `datasets/`: ETH/UCY dataset files used by the experiments.
- `results/`: validation/test CSVs, metric summaries, and saved minimum-distance arrays.
- `checkpoint/`: model checkpoints retained for reproduction.
- `complete_flags/`: run completion markers used by resumable runners.
- `logs/`: training and monitoring logs.

## Documentation

- `Collision_Aware_Trajectory_Prediction_Plan.md`: original/early project plan.
- `Local_CUDA_40run_K20_Experiment_Plan.md`: local CUDA 40-run K=20 plan.
- `Datasetwise_Model_Comparison_K20.md`: dataset-wise comparison notes.
- `Model_Comparison_K20.md`: global model comparison notes.
- `Team_Meeting_Report_Discussion_Summary_EN.md`: English meeting summary.
- `Full_Score_Report_Improvement_Recommendations.md`: full-score-oriented improvement checklist.

## Reproducing the Main Report Assets

From the project root:

```bash
python generate_final_report_assets.py
python generate_improved_report_assets.py
```

To compile the improved report, run LaTeX from the `report/` directory:

```bash
pdflatex main_fullscore_improved.tex
bibtex main_fullscore_improved
pdflatex main_fullscore_improved.tex
pdflatex main_fullscore_improved.tex
```

If using Overleaf, upload the full `report/` directory and set `main_fullscore_improved.tex` as the main file.

## Notes

- The main quantitative claims are based on local full 250-epoch K=20 experiments.
- Colab experiments are used as reproduction and K-sensitivity evidence.
- The team contribution table in the improved report still uses placeholder member names and should be replaced before final submission.
