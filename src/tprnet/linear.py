"""Linear branch: class-balanced L2 logistic regression, regularisation chosen by inner subject-wise cross-validation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config as cf


def balanced_weights(y: torch.Tensor) -> torch.Tensor:
    cnt = torch.bincount(y, minlength=2).float()
    return torch.where(y == 1, len(y) / (2 * cnt[1]), len(y) / (2 * cnt[0]))


def fit_logistic(X: torch.Tensor, y: torch.Tensor, C: float, iters: int = cf.LBFGS_ITERS):
    """Minimise mean class-balanced log-loss + ||w||^2 / (2 n C) with L-BFGS; returns (w, b)."""
    n, d = X.shape
    sw = balanced_weights(y)
    s = 2 * y.float() - 1
    w = torch.zeros(d, device=X.device, requires_grad=True)
    b = torch.zeros(1, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w + b
        obj = (sw * F.softplus(-s * z)).sum() / sw.sum() + 0.5 / (n * C) * (w ** 2).sum()
        obj.backward()
        return obj
    opt.step(closure)
    return w.detach(), b.detach()


def weighted_logloss(y: np.ndarray, z: np.ndarray) -> float:
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-12), 0.5 / max(1 - y.mean(), 1e-12))
    return float(np.mean(w * (np.logaddexp(0, z) - y * z)))


def best_column(y: np.ndarray, oof: np.ndarray) -> int:
    """Column with the best out-of-fold AUROC; ties (within 1e-4) broken by the lower class-balanced log-loss."""
    auc = np.array([roc_auc_score(y, oof[:, j]) for j in range(oof.shape[1])])
    tied = np.where(auc >= auc.max() - 1e-4)[0]
    return int(tied[int(np.argmin([weighted_logloss(y, oof[:, t]) for t in tied]))])


def inner_folds(subjects: np.ndarray, y_subjects: np.ndarray, seed: int):
    k = min(cf.INNER_K, int(np.bincount(y_subjects).min()))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed % (2 ** 31)).split(subjects, y_subjects))


def fit_linear_branch(X: torch.Tensor, y: np.ndarray, groups: np.ndarray, seed: int, c_grid=cf.C_GRID, iters=cf.LBFGS_ITERS):
    """Choose C on inner subject-wise folds, refit on all rows.

    X: training segments (n, d); y: segment labels; groups: subject of each segment.
    Returns w, b, C, the inner out-of-fold logits at the chosen C and the inner folds (reused by the capacity rule).
    """
    subjects, first = np.unique(groups, return_index=True)
    folds = inner_folds(subjects, y[first], seed)
    yt = torch.from_numpy(y).to(X.device)
    oof = np.zeros((len(X), len(c_grid)))
    for itr, iva in folds:
        a = torch.from_numpy(np.where(np.isin(groups, subjects[itr]))[0]).to(X.device)
        v = np.where(np.isin(groups, subjects[iva]))[0]
        for j, C in enumerate(c_grid):
            w, b = fit_logistic(X[a], yt[a], C, iters)
            oof[v, j] = (X[torch.from_numpy(v).to(X.device)] @ w + b).cpu().numpy()
    j = best_column(y, oof)
    w, b = fit_logistic(X, yt, c_grid[j], iters)
    return w, b, c_grid[j], oof[:, j], (subjects, folds)
