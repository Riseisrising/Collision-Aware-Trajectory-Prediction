# Import Notes

Source archive: `DLproject-Social-STGCNN-Trajectory-Prediction.zip`

Imported on: 2026-05-06

This folder preserves the teammate's Social-STGCNN project package as a standalone contribution inside the combined GitHub repository. The code and experiment outputs are kept together because many scripts and notebooks assume local relative paths such as `datasets/`, `checkpoint/`, and protocol output folders.

The import excluded nested repository/editor/cache files:

- `.git/`
- `.claude/`
- `.vscode/`
- `__pycache__/`
- `.ipynb_checkpoints/`
- `*.pyc`

To run this package independently, start from this directory:

```bash
cd team_contributions/social_stgcnn_member
python -m pip install -r requirements.txt
python train.py --help
python test.py --help
```

For the cleaned project implementation, use the repository root `src/` and `scripts/` layout documented in the top-level `README.md`.
