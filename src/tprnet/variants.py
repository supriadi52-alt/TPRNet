"""Controls of the article: each replaces one choice of TPRNet by the alternative used in other models.

All controls use the linear branch (C chosen on inner subject-wise folds) unless stated otherwise.
"""
from __future__ import annotations

import numpy as np
import torch

from .geometry import BANDS5, chunks, compressed_tangent, per_subject_tangent, population_tangent, zscore
from .linear import fit_linear_branch, fit_logistic

BROADBAND = [5]


def _linear(X, train_seg, test_seg, y_seg, seg_sub, seed):
    dev = X.device
    tr_t = torch.from_numpy(train_seg).to(dev)
    w, b, C, _, _ = fit_linear_branch(X[tr_t], y_seg[train_seg], seg_sub[train_seg], seed)
    return (X[torch.from_numpy(test_seg).to(dev)] @ w + b).cpu().numpy(), dict(C=C, w=w.cpu().numpy())


def fb_ts_lr(cond, Lsub, train_subjects, train_seg, test_seg, seed, device):
    """FB-TS+LR: five bands, tangent space at the log-Euclidean mean of all training subjects, z-scored, tuned C."""
    X = population_tangent(cond["cov"], cond["seg_sub"], Lsub, train_subjects, device)
    X = zscore(X, torch.from_numpy(train_seg).to(device))
    return _linear(X, train_seg, test_seg, cond["y"][cond["seg_sub"]], cond["seg_sub"], seed), X


def per_subject_reference(cond, Lsub, train_seg, test_seg, seed, device):
    """Each segment whitened by its own subject's mean (as in Riemannian alignment)."""
    X = zscore(per_subject_tangent(cond["cov"], cond["seg_sub"], Lsub, device), torch.from_numpy(train_seg).to(device))
    return _linear(X, train_seg, test_seg, cond["y"][cond["seg_sub"]], cond["seg_sub"], seed), X


def compression_before_log(cond, Lsub, train_subjects, train_seg, test_seg, seed, device):
    """Projection to the floor(C/2) leading eigenvectors of the training reference before the logarithm."""
    X = zscore(compressed_tangent(cond["cov"], cond["seg_sub"], Lsub, train_subjects, device), torch.from_numpy(train_seg).to(device))
    return _linear(X, train_seg, test_seg, cond["y"][cond["seg_sub"]], cond["seg_sub"], seed), X


def ts_lr_broadband(cond, Lsub, train_subjects, train_seg, test_seg, device, C=1.0):
    """TS+LR baseline (Barachant et al., 2013): broadband covariance, tangent space at the training mean, C = 1."""
    X = population_tangent(cond["cov"], cond["seg_sub"], Lsub, train_subjects, device, bands=BROADBAND)
    y_seg = cond["y"][cond["seg_sub"]]
    w, b = fit_logistic(X[torch.from_numpy(train_seg).to(device)], torch.from_numpy(y_seg[train_seg]).to(device), C)
    return (X[torch.from_numpy(test_seg).to(device)] @ w + b).cpu().numpy(), dict(C=C)


def power_coupling_features(cov: np.ndarray, device):
    """Log-variance of every electrode (power) and Fisher-z correlation of every electrode pair (coupling), five bands."""
    S = torch.from_numpy(cov[:, BANDS5]).double()
    v = torch.diagonal(S, dim1=-2, dim2=-1).clamp_min(1e-12)
    R = S / torch.sqrt(v[..., :, None] * v[..., None, :])
    iu = torch.triu_indices(S.shape[-1], S.shape[-1], 1)
    zc = torch.atanh(R[..., iu[0], iu[1]].clamp(-0.999999, 0.999999))
    return torch.log(v).flatten(1).float().to(device), zc.flatten(1).float().to(device)
