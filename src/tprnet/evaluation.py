"""Folds, subject decisions, metrics and paired statistics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from scipy.stats import t as t_dist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config as cf


def outer_folds(y: np.ndarray, scheme: str, seed: int = cf.SPLIT_SEED):
    """'kfold': stratified subject-wise 10-fold; 'loso': one test subject per fold."""
    if scheme == "loso":
        n = len(y)
        return [(np.setdiff1d(np.arange(n), [i]), np.array([i])) for i in range(n)]
    return list(StratifiedKFold(cf.N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z)))


def subject_probability(p_seg: np.ndarray, seg_sub: np.ndarray, n_subjects: int) -> np.ndarray:
    """Mean segment probability of each subject (the subject decision is this value >= 0.5)."""
    return pd.Series(p_seg).groupby(seg_sub).mean().reindex(np.arange(n_subjects)).to_numpy()


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    se, sp, pr = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    return dict(acc=100 * (tp + tn) / len(y), bal_acc=100 * (se + sp) / 2, sens=100 * se, spec=100 * sp,
                f1=100 * 2 * pr * se / max(pr + se, 1e-12), auroc=100 * roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan)


def run_metrics(y_sub: np.ndarray, seg_sub: np.ndarray, p_seg: np.ndarray) -> dict:
    """Subject-level metrics of one run (one model seed) plus segment accuracy."""
    m = binary_metrics(y_sub, subject_probability(p_seg, seg_sub, len(y_sub)))
    m["seg_acc"] = 100 * ((p_seg >= 0.5) == y_sub[seg_sub]).mean()
    return m


def bootstrap_ci(correct: np.ndarray, n_boot: int = cf.N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    bs = [100 * correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_difference_ci(a_correct, b_correct, n_boot: int = cf.N_BOOT, seed: int = 0):
    """Bootstrap 95% CI over subjects of the difference in subject accuracy (a - b)."""
    a, b = np.asarray(a_correct, float), np.asarray(b_correct, float)
    rng = np.random.default_rng(seed)
    d = [100 * (a[i] - b[i]).mean() for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
    return 100 * (a - b).mean(), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def mcnemar(a_correct, b_correct):
    """Exact McNemar test: (subjects only a got right, subjects only b got right, p)."""
    a, b = np.asarray(a_correct).astype(bool), np.asarray(b_correct).astype(bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return n10, n01, (float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0)


def corrected_t(d) -> float:
    """Corrected resampled t-test over folds (Nadeau & Bengio, 2003) with a 1/9 test/train ratio."""
    d = np.asarray(d, float)
    k, v = len(d), d.var(ddof=1) if len(d) > 1 else 0.0
    return 1.0 if (k < 2 or v <= 0) else float(2 * t_dist.sf(abs(d.mean() / math.sqrt((1 / k + 0.1 / 0.9) * v)), k - 1))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def within_subject_share(z: np.ndarray, seg_sub: np.ndarray) -> float:
    """rho_w: share of the variance of the segment logits that lies within subjects."""
    s = pd.Series(z)
    within = ((s - s.groupby(seg_sub).transform("mean")) ** 2).sum()
    return float(within / ((s - s.mean()) ** 2).sum())


def dprime(z: np.ndarray, seg_sub: np.ndarray, y_sub: np.ndarray) -> float:
    """Standardised separation of the subject-mean logits of the two groups (pooled SD)."""
    mz = pd.Series(z).groupby(seg_sub).mean().to_numpy()
    a, b = mz[y_sub == 1], mz[y_sub == 0]
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / max(sp, 1e-12))
