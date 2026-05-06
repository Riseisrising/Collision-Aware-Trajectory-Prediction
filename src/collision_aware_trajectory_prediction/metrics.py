import math

import numpy as np
import torch


def ade(predAll, targetAll, count_):
    All = len(predAll)
    sum_all = 0
    for s in range(All):
        pred = np.swapaxes(predAll[s][:, :count_[s], :], 0, 1)
        target = np.swapaxes(targetAll[s][:, :count_[s], :], 0, 1)

        N = pred.shape[0]
        T = pred.shape[1]
        sum_ = 0
        for i in range(N):
            for t in range(T):
                sum_ += math.sqrt((pred[i, t, 0] - target[i, t, 0]) ** 2 +
                                  (pred[i, t, 1] - target[i, t, 1]) ** 2)
        sum_all += sum_ / (N * T)

    return sum_all / All


def fde(predAll, targetAll, count_):
    All = len(predAll)
    sum_all = 0
    for s in range(All):
        pred = np.swapaxes(predAll[s][:, :count_[s], :], 0, 1)
        target = np.swapaxes(targetAll[s][:, :count_[s], :], 0, 1)
        N = pred.shape[0]
        T = pred.shape[1]
        sum_ = 0
        for i in range(N):
            for t in range(T - 1, T):
                sum_ += math.sqrt((pred[i, t, 0] - target[i, t, 0]) ** 2 +
                                  (pred[i, t, 1] - target[i, t, 1]) ** 2)
        sum_all += sum_ / N

    return sum_all / All


def seq_to_nodes(seq_, max_nodes=88):
    seq_ = seq_.squeeze()
    seq_len = seq_.shape[2]

    V = np.zeros((seq_len, max_nodes, 2))
    for s in range(seq_len):
        step_ = seq_[:, :, s]
        for h in range(len(step_)):
            V[s, h, :] = step_[h]

    return V.squeeze()


def nodes_rel_to_nodes_abs(nodes, init_node):
    nodes_ = np.zeros_like(nodes)
    for s in range(nodes.shape[0]):
        for ped in range(nodes.shape[1]):
            nodes_[s, ped, :] = np.sum(nodes[:s + 1, ped, :], axis=0) + init_node[ped, :]

    return nodes_.squeeze()


def _as_traj_array(traj):
    traj = np.asarray(traj)
    if traj.ndim == 2:
        traj = traj[:, None, :]
    return traj


def _pairwise_distances(traj, eps=1e-8):
    """Return all upper-triangular pairwise distances with shape (T, P)."""
    traj = _as_traj_array(traj)
    T, N, _ = traj.shape
    if N < 2:
        return np.zeros((T, 0), dtype=float)
    diff = traj[:, :, None, :] - traj[:, None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1) + eps)
    iu = np.triu_indices(N, k=1)
    return dist[:, iu[0], iu[1]]


def _pairwise_deltas(traj):
    """Return all upper-triangular pairwise deltas with shape (T, P, 2)."""
    traj = _as_traj_array(traj)
    T, N, _ = traj.shape
    if N < 2:
        return np.zeros((T, 0, 2), dtype=float)
    iu = np.triu_indices(N, k=1)
    return traj[:, iu[0], :] - traj[:, iu[1], :]


def _pairwise_min_distance(traj, eps=1e-8):
    """Minimum pairwise distance for each timestep."""
    dist = _pairwise_distances(traj, eps=eps)
    if dist.shape[1] == 0:
        return np.full(dist.shape[0], np.inf)
    return dist.min(axis=1)


def has_collision(traj, d_col=0.2):
    """Does this single sampled trajectory contain any collision?"""
    return bool((_pairwise_min_distance(traj) < d_col).any())


def collision_rate(samples, d_col=0.2):
    """Fraction of sampled trajectories containing at least one collision."""
    if len(samples) == 0:
        return 0.0
    return float(np.mean([has_collision(s, d_col) for s in samples]))


def scene_ade(sample, target):
    """Scene-level ADE, averaged over all peds and timesteps."""
    sample = _as_traj_array(sample)
    target = _as_traj_array(target)
    return float(np.sqrt(((sample - target) ** 2).sum(-1)).mean())


def _collision_severity(traj, d_col=0.2):
    """Collision severity for a single sampled trajectory.

    Returns mean penetration depth over colliding pair-frames, max penetration
    depth, and the percentage of future frames containing any collision.
    """
    dist = _pairwise_distances(traj)
    if dist.shape[1] == 0:
        return {
            'MeanPenetration': 0.0,
            'MaxPenetration': 0.0,
            'MeanColFrames_pct': 0.0,
        }

    penetration = np.maximum(d_col - dist, 0.0)
    hit = penetration > 0.0
    if hit.any():
        mean_pen = float(penetration[hit].mean())
        max_pen = float(penetration.max())
    else:
        mean_pen = 0.0
        max_pen = 0.0

    frame_hit = hit.any(axis=1)
    return {
        'MeanPenetration': mean_pen,
        'MaxPenetration': max_pen,
        'MeanColFrames_pct': float(100.0 * frame_hit.mean()),
    }


def _min_distance_over_sample(traj):
    """Global minimum pairwise distance over the whole sampled scene."""
    dist = _pairwise_distances(traj)
    if dist.shape[1] == 0:
        return float('inf')
    return float(dist.min())


def _compute_ttc(traj, dt=0.4):
    """Compute time-to-collision statistics for a sampled trajectory.

    TTC is estimated as distance / approach_speed for approaching pairs.
    When no pair is approaching, the prediction horizon is returned as a
    conservative safe value so aggregate tables remain finite.
    """
    traj = _as_traj_array(traj)
    T, N, _ = traj.shape
    horizon = max(float((T - 1) * dt), float(dt))
    if T < 2 or N < 2:
        return horizon, horizon

    delta = _pairwise_deltas(traj)
    rel_vel = (delta[1:] - delta[:-1]) / max(float(dt), 1e-8)
    r = delta[:-1]
    dist = np.sqrt((r ** 2).sum(-1) + 1e-8)
    approach_speed = -np.sum(r * rel_vel, axis=-1) / dist

    valid = approach_speed > 1e-8
    if not valid.any():
        return horizon, horizon

    ttc = dist[valid] / approach_speed[valid]
    ttc = ttc[np.isfinite(ttc) & (ttc >= 0.0)]
    if len(ttc) == 0:
        return horizon, horizon

    ttc = np.minimum(ttc, horizon)
    return float(ttc.min()), float(ttc.mean())


def _sigmoid_np(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _analytical_collision_prob_from_samples(V_pred_np, start_pos_np, d_col=0.2,
                                            beta=10.0):
    """Analytic collision probability from predicted Gaussian parameters.

    Despite the historical function name, V_pred_np is not a sampled
    trajectory. It is the model output tensor with shape (T, N, 5).
    """
    V_pred_np = np.asarray(V_pred_np)
    start_pos_np = np.asarray(start_pos_np)
    if V_pred_np.ndim != 3 or V_pred_np.shape[1] < 2:
        return 0.0, 0.0

    T, N, _ = V_pred_np.shape
    mu_rel = V_pred_np[..., :2]
    sx = np.exp(np.clip(V_pred_np[..., 2], -20.0, 20.0))
    sy = np.exp(np.clip(V_pred_np[..., 3], -20.0, 20.0))
    rho = np.clip(np.tanh(V_pred_np[..., 4]), -0.99, 0.99)

    cov_rel = np.zeros((T, N, 2, 2), dtype=float)
    cov_rel[..., 0, 0] = sx * sx
    cov_rel[..., 0, 1] = rho * sx * sy
    cov_rel[..., 1, 0] = rho * sx * sy
    cov_rel[..., 1, 1] = sy * sy

    mu_abs = np.cumsum(mu_rel, axis=0) + start_pos_np[None, :, :]
    cov_abs = np.cumsum(cov_rel, axis=0)

    iu = np.triu_indices(N, k=1)
    mu_delta = mu_abs[:, iu[0], :] - mu_abs[:, iu[1], :]
    cov_delta = cov_abs[:, iu[0], :, :] + cov_abs[:, iu[1], :, :]

    mean_q = np.sum(mu_delta ** 2, axis=-1)
    mean_q = mean_q + cov_delta[..., 0, 0] + cov_delta[..., 1, 1]

    sigma_sq = np.matmul(cov_delta, cov_delta)
    trace_sigma_sq = sigma_sq[..., 0, 0] + sigma_sq[..., 1, 1]
    mu_col = mu_delta[..., None, :]
    mu_row = mu_delta[..., :, None]
    mu_sigma_mu = np.matmul(np.matmul(mu_col, cov_delta), mu_row).squeeze(-1).squeeze(-1)
    var_q = 2.0 * trace_sigma_sq + 4.0 * mu_sigma_mu

    scale = np.sqrt(np.maximum(var_q, 1e-8))
    standardized_margin = (d_col * d_col - mean_q) / scale
    prob = _sigmoid_np(beta * standardized_margin)
    return float(prob.mean()), float(prob.max())


def collision_metrics(samples, target, d_col=0.2, d_near=0.5, dt=0.4,
                      V_pred_np=None, start_pos_np=None):
    """Full collision-risk evaluation for one scene.

    samples: list of K sampled predictions, each (T, N, 2) absolute positions.
    target:  ground-truth future absolute positions, shape (T, N, 2).
    """
    if len(samples) == 0:
        return {
            'ColRate_avg': 0.0,
            'ColRate_minADE': 0.0,
            'MeanPenetration': 0.0,
            'MaxPenetration': 0.0,
            'MeanColFrames_pct': 0.0,
            'NearColRate': 0.0,
            'MinDist_mean': float('inf'),
            'MinDist_median': float('inf'),
            'MinDist_p5': float('inf'),
            'MinDist_p10': float('inf'),
            'MinDist_p25': float('inf'),
            'MinDist_arr': [],
            'MinTTC': float('inf'),
            'MeanTTC': float('inf'),
            'ColProb_avg': np.nan,
            'ColProb_max': np.nan,
        }

    flags = np.asarray([has_collision(s, d_col) for s in samples], dtype=float)
    ades = [scene_ade(s, target) for s in samples]
    best = int(np.argmin(ades))

    severities = [_collision_severity(s, d_col=d_col) for s in samples]
    min_dists = np.asarray([_min_distance_over_sample(s) for s in samples], dtype=float)
    ttcs = np.asarray([_compute_ttc(s, dt=dt) for s in samples], dtype=float)

    col_prob_avg = np.nan
    col_prob_max = np.nan
    if V_pred_np is not None and start_pos_np is not None:
        col_prob_avg, col_prob_max = _analytical_collision_prob_from_samples(
            V_pred_np, start_pos_np, d_col=d_col)

    return {
        'ColRate_avg': float(flags.mean()),
        'ColRate_minADE': float(flags[best]),
        'MeanPenetration': float(np.mean([s['MeanPenetration'] for s in severities])),
        'MaxPenetration': float(np.max([s['MaxPenetration'] for s in severities])),
        'MeanColFrames_pct': float(np.mean([s['MeanColFrames_pct'] for s in severities])),
        'NearColRate': float(np.mean((min_dists >= d_col) & (min_dists < d_near))),
        'MinDist_mean': float(np.mean(min_dists)),
        'MinDist_median': float(np.median(min_dists)),
        'MinDist_p5': float(np.percentile(min_dists, 5)),
        'MinDist_p10': float(np.percentile(min_dists, 10)),
        'MinDist_p25': float(np.percentile(min_dists, 25)),
        'MinDist_arr': min_dists.tolist(),
        'MinTTC': float(ttcs[:, 0].min()),
        'MeanTTC': float(ttcs[:, 1].mean()),
        'ColProb_avg': col_prob_avg,
        'ColProb_max': col_prob_max,
    }


def closer_to_zero(current, new_v):
    dec = min([(abs(current), current), (abs(new_v), new_v)])[1]
    return dec != current


def bivariate_loss(V_pred, V_trgt):
    normx = V_trgt[:, :, 0] - V_pred[:, :, 0]
    normy = V_trgt[:, :, 1] - V_pred[:, :, 1]

    sx = torch.exp(V_pred[:, :, 2])
    sy = torch.exp(V_pred[:, :, 3])
    corr = torch.tanh(V_pred[:, :, 4])

    sxsy = sx * sy
    z = (normx / sx) ** 2 + (normy / sy) ** 2 - 2 * ((corr * normx * normy) / sxsy)
    negRho = 1 - corr ** 2

    result = torch.exp(-z / (2 * negRho))
    denom = 2 * np.pi * (sxsy * torch.sqrt(negRho))
    result = result / denom

    epsilon = 1e-20
    result = -torch.log(torch.clamp(result, min=epsilon))
    return torch.mean(result)
