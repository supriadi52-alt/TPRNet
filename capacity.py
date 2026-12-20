"""Capacity-adaptive classifier: blend weight lambda chosen on the training subjects by the one-standard-error rule."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config as cf


def subject_losses(y: np.ndarray, groups: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Class-balanced log-loss of every segment, averaged within each subject."""
    n, n1 = len(y), y.sum()
    cw = np.where(y == 1, n / (2 * max(n1, 1)), n / (2 * max(n - n1, 1)))
    loss = cw * (np.logaddexp(0, z) - y * z)
    return pd.Series(loss).groupby(groups).mean().to_numpy()


def one_se_lambda(y: np.ndarray, groups: np.ndarray, oof_lin: np.ndarray, oof_mlp: np.ndarray, grid=cf.LAMBDA_GRID) -> float:
    """Smallest lambda whose mean subject loss lies within one standard error (over training subjects) of the minimum.

    oof_lin, oof_mlp: inner out-of-fold logits of the two branches for every training segment.
    lambda = 0 is the linear branch exactly.
    """
    L = np.stack([subject_losses(y, groups, (1 - lam) * oof_lin + lam * oof_mlp) for lam in grid], 1)
    m = L.mean(0)
    j = int(np.argmin(m))
    se = L[:, j].std(ddof=1) / math.sqrt(len(L))
    return grid[int(np.where(m <= m[j] + se)[0].min())]
