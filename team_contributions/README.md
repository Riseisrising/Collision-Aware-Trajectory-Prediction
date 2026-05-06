# Team Contributions

This directory preserves teammate-delivered project packages alongside the cleaned main implementation.

## social_stgcnn_member

Imported from `DLproject-Social-STGCNN-Trajectory-Prediction.zip` on 2026-05-06.

The imported package keeps the teammate's original Social-STGCNN code, baseline checkpoints, notebooks, datasets, protocol A/B/C experiment outputs, plots, and result CSVs. The import intentionally excludes nested repository/editor/runtime noise:

- `.git/`
- `.claude/`
- `.vscode/`
- `__pycache__/`
- `.ipynb_checkpoints/`
- `*.pyc`

Key locations:

- `social_stgcnn_member/README.MD`: original package README.
- `social_stgcnn_member/baseline_lstm/`: Social-LSTM baseline checkpoints and curves.
- `social_stgcnn_member/baseline_gat/`: Social-GAT baseline checkpoints and curves.
- `social_stgcnn_member/baseline_stgcnn/`: Social-STGCNN baseline artifacts.
- `social_stgcnn_member/protocolA_training/`: protocol A collision-loss experiment outputs.
- `social_stgcnn_member/protocolB_training/`: protocol B fine-tuning outputs.
- `social_stgcnn_member/protocolC_specialized_training/`: protocol C specialized fine-tuning outputs.
- `social_stgcnn_member/datasets/`: teammate package copy of ETH/UCY dataset splits.
