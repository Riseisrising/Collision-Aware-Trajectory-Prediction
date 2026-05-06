# Protocol A Local Completion Notes

This package preserves the group draft's original Protocol A table values.

Added files:

- `tables/protocol_a_local_completion.tex`
- `tables/protocol_a_local_completion.csv`

Source data:

- `Collision-Aware-Trajectory-Prediction/results/stageD_final_test_k20_with_methods.csv`

Scope:

- Full 250-epoch local K=20 runs.
- Five ETH/UCY scenes: ETH, HOTEL, UNIV, ZARA1, ZARA2.
- Eight collision-aware losses: hinge, exp, inv, gauss, ecp, analytic, ttc, social_mask.
- Existing group-draft rows for UNIV/ZARA2 baseline, hinge, exp, inv, gauss, and ecp are not replaced.

Small compile-compatibility fixes:

- Removed unavailable local packages `float` and `placeins`.
- Replaced `[H]` floats with `[htbp]`.
- Fixed the local image path for `Trajectory_visualization.png`.
- Converted a few Unicode characters to LaTeX/ASCII equivalents for local MiKTeX compatibility.
