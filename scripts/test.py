import argparse
import copy
import glob
import os
import pickle
from collections import defaultdict

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import torch.distributions.multivariate_normal as torchdist
from torch.utils.data import DataLoader

from collision_aware_trajectory_prediction.metrics import collision_metrics, nodes_rel_to_nodes_abs, seq_to_nodes
from collision_aware_trajectory_prediction.model import social_stgcnn
from collision_aware_trajectory_prediction.paths import CHECKPOINT_DIR, DATASETS_DIR
from collision_aware_trajectory_prediction.utils import TrajectoryDataset


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _as_scene_array(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    return arr


def _mean_or_nan(values):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0 or np.all(np.isnan(arr)):
        return np.nan
    return float(np.nanmean(arr))


def _build_model(args):
    return social_stgcnn(
        n_stgcnn=args.n_stgcnn,
        n_txpcnn=args.n_txpcnn,
        output_feat=args.output_size,
        seq_len=args.obs_seq_len,
        kernel_size=args.kernel_size,
        pred_seq_len=args.pred_seq_len,
    ).to(device)


def evaluate_loader(model, loader, ksteps=20, d_col=0.2, dt=0.4,
                    return_raw=False):
    """Evaluate a model and return an aggregate metrics dictionary."""
    model.eval()
    ade_bigls = []
    fde_bigls = []
    metric_values = defaultdict(list)
    min_dist_arr = []
    raw_data_dict = {}

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            batch = [tensor.to(device) for tensor in batch]
            (obs_traj, pred_traj_gt, obs_traj_rel, pred_traj_gt_rel,
             non_linear_ped, loss_mask, V_obs, A_obs, V_tr, A_tr) = batch

            num_objs = obs_traj.shape[1]
            V_obs_tmp = V_obs.permute(0, 3, 1, 2)
            V_pred, _ = model(V_obs_tmp, A_obs.squeeze())
            V_pred = V_pred.permute(0, 2, 3, 1).squeeze()[:, :num_objs, :]
            V_tr = V_tr.squeeze()[:, :num_objs, :]

            sx = torch.exp(V_pred[:, :, 2])
            sy = torch.exp(V_pred[:, :, 3])
            corr = torch.tanh(V_pred[:, :, 4]).clamp(-0.99, 0.99)
            cov = torch.zeros(V_pred.shape[0], V_pred.shape[1], 2, 2, device=device)
            cov[:, :, 0, 0] = sx * sx
            cov[:, :, 0, 1] = corr * sx * sy
            cov[:, :, 1, 0] = corr * sx * sy
            cov[:, :, 1, 1] = sy * sy
            mvn = torchdist.MultivariateNormal(V_pred[:, :, :2], cov)

            V_x = _as_scene_array(seq_to_nodes(obs_traj.data.cpu().numpy().copy()))
            start_pos_np = V_x[-1, :num_objs, :].copy()
            V_y_abs = nodes_rel_to_nodes_abs(
                V_tr.data.cpu().numpy().copy(), start_pos_np.copy())
            V_y_abs = _as_scene_array(V_y_abs)[:, :num_objs, :]

            V_pred_np = V_pred.data.cpu().numpy().copy()
            ade_per_ped = {n: [] for n in range(num_objs)}
            fde_per_ped = {n: [] for n in range(num_objs)}
            samples = []

            if return_raw:
                raw_data_dict[step] = {
                    'obs': copy.deepcopy(V_x[:, :num_objs, :]),
                    'trgt': copy.deepcopy(V_y_abs),
                    'pred': [],
                    'V_pred': copy.deepcopy(V_pred_np),
                    'start_pos': copy.deepcopy(start_pos_np),
                }

            for _ in range(ksteps):
                sampled_rel = mvn.sample()
                sampled_abs = nodes_rel_to_nodes_abs(
                    sampled_rel.data.cpu().numpy().copy(), start_pos_np.copy())
                sampled_abs = _as_scene_array(sampled_abs)[:, :num_objs, :]
                samples.append(sampled_abs)

                if return_raw:
                    raw_data_dict[step]['pred'].append(copy.deepcopy(sampled_abs))

                err = np.sqrt(((sampled_abs - V_y_abs) ** 2).sum(-1))
                for n in range(num_objs):
                    ade_per_ped[n].append(float(err[:, n].mean()))
                    fde_per_ped[n].append(float(err[-1, n]))

            for n in range(num_objs):
                ade_bigls.append(min(ade_per_ped[n]))
                fde_bigls.append(min(fde_per_ped[n]))

            col = collision_metrics(
                samples, V_y_abs, d_col=d_col, dt=dt,
                V_pred_np=V_pred_np, start_pos_np=start_pos_np)
            for key, value in col.items():
                if key == 'MinDist_arr':
                    min_dist_arr.extend(value)
                else:
                    metric_values[key].append(value)

    results = {
        'ADE': float(np.mean(ade_bigls)) if ade_bigls else np.nan,
        'FDE': float(np.mean(fde_bigls)) if fde_bigls else np.nan,
    }
    for key, values in metric_values.items():
        results[key] = _mean_or_nan(values)
    results['MinDist_arr'] = min_dist_arr
    return (results, raw_data_dict) if return_raw else results


def evaluate_checkpoint(checkpoint_dir, ksteps=20, d_col=0.2, dt=0.4,
                        return_raw=False):
    """Load one checkpoint directory and evaluate it on its test split."""
    model_path = os.path.join(checkpoint_dir, 'val_best.pth')
    args_path = os.path.join(checkpoint_dir, 'args.pkl')
    with open(args_path, 'rb') as f:
        args = pickle.load(f)

    data_set = str(DATASETS_DIR / args.dataset / 'test') + os.sep
    dset_test = TrajectoryDataset(
        data_set,
        obs_len=args.obs_seq_len,
        pred_len=args.pred_seq_len,
        skip=1,
        norm_lap_matr=True,
    )
    loader_test = DataLoader(
        dset_test,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = _build_model(args)
    model.load_state_dict(torch.load(model_path, map_location=device))
    return evaluate_loader(
        model, loader_test, ksteps=ksteps, d_col=d_col, dt=dt,
        return_raw=return_raw)


def test(KSTEPS=20, D_COL=0.2, DT=0.4):
    """Backward-compatible wrapper for older scripts using globals."""
    global loader_test, model
    results, raw_data_dict = evaluate_loader(
        model, loader_test, ksteps=KSTEPS, d_col=D_COL, dt=DT,
        return_raw=True)
    return (
        results['ADE'],
        results['FDE'],
        results['ColRate_avg'],
        results['ColRate_minADE'],
        raw_data_dict,
    )


def _print_results(name, results):
    keys = [
        'ADE', 'FDE', 'ColRate_avg', 'ColRate_minADE',
        'MeanPenetration', 'MaxPenetration', 'MeanColFrames_pct',
        'NearColRate', 'MinDist_p5', 'MinTTC', 'ColProb_max',
    ]
    print(f'Evaluating model: {name}')
    for key in keys:
        value = results.get(key, np.nan)
        print(f'  {key}: {value:.4f}' if np.isfinite(value) else f'  {key}: nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pattern', default=str(CHECKPOINT_DIR / '*social-stgcnn*'))
    ap.add_argument('--ksteps', type=int, default=20)
    ap.add_argument('--d_col', type=float, default=0.2)
    ap.add_argument('--dt', type=float, default=0.4)
    args = ap.parse_args()

    exps = sorted(glob.glob(args.pattern))
    print('*' * 50)
    print('Number of samples:', args.ksteps)
    print('Collision threshold:', args.d_col)
    print('Model directories:', exps)
    print('*' * 50)

    rows = []
    for exp_path in exps:
        if not os.path.exists(os.path.join(exp_path, 'val_best.pth')):
            print(f'[skip] {exp_path} (no val_best.pth)')
            continue
        results = evaluate_checkpoint(
            exp_path, ksteps=args.ksteps, d_col=args.d_col, dt=args.dt)
        _print_results(exp_path, results)
        rows.append(results)

    if rows:
        print('*' * 50)
        for key in ['ADE', 'FDE', 'ColRate_avg', 'ColRate_minADE',
                    'MeanPenetration', 'MeanColFrames_pct', 'NearColRate']:
            print(f'Avg {key}: {_mean_or_nan([r.get(key, np.nan) for r in rows]):.4f}')


if __name__ == '__main__':
    main()
