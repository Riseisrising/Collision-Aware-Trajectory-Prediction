"""Collision-aware auxiliary losses for Social-STGCNN.

The model predicts a bivariate Gaussian over relative displacements for
each future timestep and pedestrian:

    V_pred: (T, N, 5) = [mu_x, mu_y, log_sigma_x, log_sigma_y, rho_raw]

The losses below convert those relative predictions to absolute positions
using the last observed absolute position. Mean-only losses operate on the
predicted mean path. Distribution-aware losses also use the predicted
variance and correlation.
"""
import torch


def _rel_means_to_abs(mu_rel, start_pos):
    """Convert relative-displacement means to absolute positions."""
    return torch.cumsum(mu_rel, dim=0) + start_pos.unsqueeze(0)


def _zero(V_pred):
    return torch.zeros((), device=V_pred.device, dtype=V_pred.dtype)


def _pair_indices(N, device):
    return torch.triu_indices(N, N, offset=1, device=device)


def _pair_distances(abs_pos, eps=1e-8):
    """Upper-triangular pairwise distances per timestep.

    abs_pos: (T, N, 2) -> (T, P), where P = N * (N - 1) / 2.
    """
    T, N, _ = abs_pos.shape
    if N < 2:
        return abs_pos.new_zeros((T, 0))
    iu = _pair_indices(N, abs_pos.device)
    delta = abs_pos[:, iu[0], :] - abs_pos[:, iu[1], :]
    return torch.sqrt((delta ** 2).sum(-1) + eps)


def _pair_deltas(abs_pos):
    """Upper-triangular pairwise position deltas per timestep."""
    T, N, _ = abs_pos.shape
    if N < 2:
        return abs_pos.new_zeros((T, 0, 2))
    iu = _pair_indices(N, abs_pos.device)
    return abs_pos[:, iu[0], :] - abs_pos[:, iu[1], :]


def _relative_covariances(V_pred):
    """Build per-step bivariate covariance matrices from model outputs."""
    sx = torch.exp(V_pred[..., 2])
    sy = torch.exp(V_pred[..., 3])
    rho = torch.tanh(V_pred[..., 4]).clamp(-0.99, 0.99)

    cov = V_pred.new_zeros((*V_pred.shape[:2], 2, 2))
    cov[..., 0, 0] = sx * sx
    cov[..., 0, 1] = rho * sx * sy
    cov[..., 1, 0] = rho * sx * sy
    cov[..., 1, 1] = sy * sy
    return cov


def _pair_delta_distribution(V_pred, start_pos):
    """Distribution of absolute pairwise deltas.

    Assumption: relative displacement predictions are independent across
    future timesteps and pedestrians. Therefore absolute position covariance
    at time t is the cumulative sum of per-step covariances, and pairwise
    delta covariance is cov_i + cov_j.

    Returns:
        mu_delta:  (T, P, 2)
        cov_delta: (T, P, 2, 2)
    """
    T, N, _ = V_pred.shape
    if N < 2:
        return V_pred.new_zeros((T, 0, 2)), V_pred.new_zeros((T, 0, 2, 2))

    mu_abs = _rel_means_to_abs(V_pred[..., :2], start_pos)
    cov_abs = torch.cumsum(_relative_covariances(V_pred), dim=0)

    iu = _pair_indices(N, V_pred.device)
    mu_delta = mu_abs[:, iu[0], :] - mu_abs[:, iu[1], :]
    cov_delta = cov_abs[:, iu[0], :, :] + cov_abs[:, iu[1], :, :]
    return mu_delta, cov_delta


def _analytic_collision_matrix(V_pred, start_pos, d_min=0.2, beta=10.0):
    """Approximate P(||delta|| < d_min) for each timestep and pair.

    For delta ~ N(mu, Sigma), Q = ||delta||^2 has:
        E[Q]   = tr(Sigma) + ||mu||^2
        Var[Q] = 2 tr(Sigma^2) + 4 mu^T Sigma mu

    We approximate the noncentral chi-square CDF with a sigmoid on the
    standardized margin d_min^2 - E[Q]. This is deterministic and fully
    differentiable, unlike Monte-Carlo ECP.
    """
    mu_delta, cov_delta = _pair_delta_distribution(V_pred, start_pos)
    if mu_delta.shape[1] == 0:
        return V_pred.new_zeros((V_pred.shape[0], 0))

    mean_q = (mu_delta ** 2).sum(-1)
    mean_q = mean_q + cov_delta[..., 0, 0] + cov_delta[..., 1, 1]

    sigma_sq = torch.matmul(cov_delta, cov_delta)
    trace_sigma_sq = sigma_sq[..., 0, 0] + sigma_sq[..., 1, 1]
    mu_col = mu_delta.unsqueeze(-2)
    mu_row = mu_delta.unsqueeze(-1)
    mu_sigma_mu = torch.matmul(torch.matmul(mu_col, cov_delta), mu_row)
    mu_sigma_mu = mu_sigma_mu.squeeze(-1).squeeze(-1)

    var_q = 2.0 * trace_sigma_sq + 4.0 * mu_sigma_mu
    scale = torch.sqrt(torch.clamp(var_q, min=1e-8))
    standardized_margin = (d_min * d_min - mean_q) / scale
    return torch.sigmoid(beta * standardized_margin)


def _ttc_collision_matrix(V_pred, start_pos, d_min=0.2,
                          ttc_threshold=2.0, ttc_beta=5.0):
    """Risk matrix based on time-to-collision of approaching pairs."""
    T, N, _ = V_pred.shape
    if N < 2:
        return V_pred.new_zeros((T, 0))

    abs_pos = _rel_means_to_abs(V_pred[..., :2], start_pos)
    delta = _pair_deltas(abs_pos)
    start_delta = _pair_deltas(start_pos.unsqueeze(0))
    prev_delta = torch.cat([start_delta, delta[:-1]], dim=0)
    rel_vel = delta - prev_delta

    dist = torch.sqrt((delta ** 2).sum(-1) + 1e-8)
    approach_speed = -((delta * rel_vel).sum(-1)) / dist
    approaching = approach_speed > 1e-6

    margin = torch.clamp(dist - d_min, min=0.0)
    ttc = margin / torch.clamp(approach_speed, min=1e-6)
    risk = torch.sigmoid(ttc_beta * (ttc_threshold - ttc))
    penetration = torch.clamp(d_min - dist, min=0.0).pow(2)
    return torch.where(approaching, risk, penetration)


def _mean_loss_matrix(name, V_pred, start_pos, d_min=0.2,
                      analytic_beta=10.0, ttc_threshold=2.0,
                      ttc_beta=5.0):
    """Return per-timestep, per-pair risks for maskable mean-style losses."""
    abs_pos = _rel_means_to_abs(V_pred[..., :2], start_pos)
    d = _pair_distances(abs_pos)

    if name == 'hinge':
        return torch.clamp(d_min - d, min=0.0).pow(2)
    if name == 'exp':
        alpha = 1.0 / max(float(d_min), 1e-6)
        return torch.exp(-alpha * d)
    if name == 'inv':
        return 1.0 / (d + max(float(d_min), 1e-6))
    if name == 'gauss':
        sigma = max(float(d_min), 1e-6)
        return torch.exp(-(d ** 2) / (2.0 * sigma * sigma))
    if name == 'analytic':
        return _analytic_collision_matrix(
            V_pred, start_pos, d_min=d_min, beta=analytic_beta)
    if name == 'ttc':
        return _ttc_collision_matrix(
            V_pred, start_pos, d_min=d_min,
            ttc_threshold=ttc_threshold, ttc_beta=ttc_beta)

    raise ValueError(f"Unsupported base collision loss '{name}'.")


def hinge_collision_loss(V_pred, start_pos, d_min=0.2):
    """Hard-margin loss: mean max(0, d_min - distance)^2."""
    if V_pred.shape[1] < 2:
        return _zero(V_pred)
    return _mean_loss_matrix('hinge', V_pred, start_pos, d_min=d_min).mean()


def exp_collision_loss(V_pred, start_pos, d_min=0.2):
    """Smooth exponential repulsion, scaled by d_min."""
    if V_pred.shape[1] < 2:
        return _zero(V_pred)
    return _mean_loss_matrix('exp', V_pred, start_pos, d_min=d_min).mean()


def inv_collision_loss(V_pred, start_pos, d_min=0.2):
    """Inverse-distance repulsion, scaled by d_min."""
    if V_pred.shape[1] < 2:
        return _zero(V_pred)
    return _mean_loss_matrix('inv', V_pred, start_pos, d_min=d_min).mean()


def gauss_collision_loss(V_pred, start_pos, d_min=0.2):
    """Gaussian potential repulsion, scaled by d_min."""
    if V_pred.shape[1] < 2:
        return _zero(V_pred)
    return _mean_loss_matrix('gauss', V_pred, start_pos, d_min=d_min).mean()


def ecp_collision_loss(V_pred, start_pos, d_min=0.2, K=10, beta=10.0):
    """Expected collision probability via reparameterized sampling."""
    T, N, _ = V_pred.shape
    if N < 2:
        return _zero(V_pred)

    mu = V_pred[..., :2]
    sx = torch.exp(V_pred[..., 2])
    sy = torch.exp(V_pred[..., 3])
    rho = torch.tanh(V_pred[..., 4]).clamp(-0.99, 0.99)

    eps1 = torch.randn(K, T, N, device=V_pred.device, dtype=V_pred.dtype)
    eps2 = torch.randn(K, T, N, device=V_pred.device, dtype=V_pred.dtype)
    sqrt_term = torch.sqrt(torch.clamp(1.0 - rho * rho, min=1e-6))

    dx = sx.unsqueeze(0) * eps1
    dy = sy.unsqueeze(0) * (rho.unsqueeze(0) * eps1 + sqrt_term.unsqueeze(0) * eps2)
    rel = torch.stack([
        mu[..., 0].unsqueeze(0) + dx,
        mu[..., 1].unsqueeze(0) + dy,
    ], dim=-1)

    abs_pos = torch.cumsum(rel, dim=1) + start_pos.view(1, 1, N, 2)
    iu = _pair_indices(N, V_pred.device)
    delta = abs_pos[:, :, iu[0], :] - abs_pos[:, :, iu[1], :]
    d = torch.sqrt((delta ** 2).sum(-1) + 1e-8)
    return torch.sigmoid(beta * (d_min - d)).mean()


def analytic_collision_loss(V_pred, start_pos, d_min=0.2, beta=10.0):
    """Analytic approximation of pairwise collision probability."""
    if V_pred.shape[1] < 2:
        return _zero(V_pred)
    return _analytic_collision_matrix(
        V_pred, start_pos, d_min=d_min, beta=beta).mean()


def ttc_collision_loss(V_pred, start_pos, d_min=0.2,
                       ttc_threshold=2.0, ttc_beta=5.0):
    """Time-to-collision loss for approaching pedestrian pairs."""
    if V_pred.shape[1] < 2:
        return _zero(V_pred)
    return _ttc_collision_matrix(
        V_pred, start_pos, d_min=d_min,
        ttc_threshold=ttc_threshold, ttc_beta=ttc_beta).mean()


def social_mask_collision_loss(V_pred, start_pos, V_tr=None, d_min=0.2,
                               d_group=0.5, mask_weight=0.1,
                               base_loss='hinge', analytic_beta=10.0,
                               ttc_threshold=2.0, ttc_beta=5.0):
    """Downweight collision penalties for GT-close social groups.

    V_tr is the ground-truth future relative displacement tensor (T, N, 2).
    If two pedestrians are close in the ground truth at a timestep, they are
    treated as a likely group and receive mask_weight instead of weight 1.0.
    """
    if V_pred.shape[1] < 2:
        return _zero(V_pred)
    if base_loss == 'social_mask':
        base_loss = 'hinge'

    risk = _mean_loss_matrix(
        base_loss, V_pred, start_pos, d_min=d_min,
        analytic_beta=analytic_beta, ttc_threshold=ttc_threshold,
        ttc_beta=ttc_beta)

    if V_tr is None:
        return risk.mean()

    gt_abs = _rel_means_to_abs(V_tr[..., :2], start_pos)
    gt_dist = _pair_distances(gt_abs)
    weights = torch.where(
        gt_dist < d_group,
        torch.full_like(gt_dist, float(mask_weight)),
        torch.ones_like(gt_dist),
    )
    return (risk * weights).sum() / torch.clamp(weights.sum(), min=1e-6)


LOSS_REGISTRY = {
    'hinge': hinge_collision_loss,
    'exp': exp_collision_loss,
    'inv': inv_collision_loss,
    'gauss': gauss_collision_loss,
    'ecp': ecp_collision_loss,
    'analytic': analytic_collision_loss,
    'ttc': ttc_collision_loss,
    'social_mask': social_mask_collision_loss,
}


def collision_loss(name, V_pred, start_pos, **kwargs):
    """Dispatch helper. name in LOSS_REGISTRY or 'none'."""
    if name is None or name == 'none':
        return _zero(V_pred)
    if name not in LOSS_REGISTRY:
        raise ValueError(
            f"Unknown collision loss '{name}'. "
            f"Options: {list(LOSS_REGISTRY)} or 'none'.")
    return LOSS_REGISTRY[name](V_pred, start_pos, **kwargs)
