"""Batch-evaluate checkpoints with extended collision-risk metrics."""
import argparse
import csv
import glob
import os

import numpy as np

from collision_aware_trajectory_prediction.paths import CHECKPOINT_DIR, RESULTS_DIR
from test import evaluate_checkpoint


DEFAULT_COLUMNS = [
    'Run',
    'ADE',
    'FDE',
    'ColRate_avg',
    'ColRate_minADE',
    'MeanPenetration',
    'MaxPenetration',
    'MeanColFrames_pct',
    'NearColRate',
    'MinDist_mean',
    'MinDist_median',
    'MinDist_p5',
    'MinDist_p10',
    'MinDist_p25',
    'MinTTC',
    'MeanTTC',
    'ColProb_avg',
    'ColProb_max',
]


PRINT_COLUMNS = [
    'Run',
    'ADE',
    'FDE',
    'ColRate_avg',
    'MeanPenetration',
    'MeanColFrames_pct',
    'NearColRate',
    'MinDist_p5',
    'ColProb_max',
]


def _fmt(value):
    if isinstance(value, str):
        return value
    try:
        if np.isfinite(value):
            return f'{float(value):.4f}'
    except TypeError:
        pass
    return 'nan'


def _expand_patterns(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(set(paths))


def _print_table(rows):
    widths = {}
    for col in PRINT_COLUMNS:
        widths[col] = max(len(col), *(len(_fmt(r.get(col, np.nan))) for r in rows))

    header = '  '.join(col.ljust(widths[col]) for col in PRINT_COLUMNS)
    print(header)
    print('-' * len(header))
    for row in rows:
        print('  '.join(_fmt(row.get(col, np.nan)).ljust(widths[col])
                        for col in PRINT_COLUMNS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pattern', nargs='+', default=[str(CHECKPOINT_DIR / '*')],
                    help='checkpoint glob pattern(s)')
    ap.add_argument('--ksteps', type=int, default=20)
    ap.add_argument('--d_col', type=float, default=0.2)
    ap.add_argument('--dt', type=float, default=0.4)
    ap.add_argument('--output', default=str(RESULTS_DIR / 'eval_all_results.csv'))
    args = ap.parse_args()

    ckpt_dirs = _expand_patterns(args.pattern)
    rows = []
    for ckpt_dir in ckpt_dirs:
        if not os.path.exists(os.path.join(ckpt_dir, 'val_best.pth')):
            continue
        print(f'[eval] {ckpt_dir}', flush=True)
        try:
            metrics = evaluate_checkpoint(
                ckpt_dir, ksteps=args.ksteps, d_col=args.d_col, dt=args.dt)
        except Exception as exc:
            print(f'  FAILED: {exc}', flush=True)
            continue

        row = {'Run': os.path.basename(os.path.normpath(ckpt_dir))}
        for col in DEFAULT_COLUMNS:
            if col != 'Run':
                row[col] = metrics.get(col, np.nan)
        rows.append(row)

    if not rows:
        print('No evaluable checkpoints found.')
        return

    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=DEFAULT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print()
    _print_table(rows)
    print(f'\nResults written to {args.output}')


if __name__ == '__main__':
    main()
