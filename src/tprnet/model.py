"""TPRNet on one outer fold: representation, both branches, capacity selection and the subject decision.

Everything is fitted on the training subjects of the fold; test subjects enter only through their covariances (and,
on TDBRAIN, their age and sex, which set their reference).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import config as cf
from . import lsf
from .capacity import one_se_lambda
from .geometry import BANDS5, shared_healthy_tangent
from .linear import best_column, fit_linear_branch


@dataclass
class FoldResult:
    test_segments: np.ndarray
    z_lin: np.ndarray                      # linear branch logits of the test segments
    C: float
    z_mlp: list = field(default_factory=list)      # nonlinear branch logits, one array per model seed
    z: list = field(default_factory=list)          # TPRNet logits, one array per model seed
    lam: list = field(default_factory=list)        # chosen blend weight per model seed
    epoch: list = field(default_factory=list)      # chosen number of epochs per model seed
    n_params: int = 0
    covariate_model: str = ""
    extra: dict = field(default_factory=dict)


def fit_branches(X: torch.Tensor, train_seg: np.ndarray, test_seg: np.ndarray, y_seg: np.ndarray, seg_sub: np.ndarray,
                 n_ch: int, n_bands: int, seed: int, model_seeds=cf.MODEL_SEEDS, use_filters: bool = True,
                 keep_models: bool = False) -> FoldResult:
    """Fit the linear branch once and the nonlinear branch per model seed; choose lambda per model seed."""
    Xtr, Xte = X[torch.from_numpy(train_seg).to(X.device)], X[torch.from_numpy(test_seg).to(X.device)]
    g_tr, y_tr = seg_sub[train_seg], y_seg[train_seg]
    w, b, C, oof_lin, (subjects, folds) = fit_linear_branch(Xtr, y_tr, g_tr, seed)
    z_lin = (Xte @ w + b).cpu().numpy()
    R = FoldResult(test_segments=test_seg, z_lin=z_lin, C=C)
    R.extra.update(w_lin=w.cpu().numpy(), b_lin=float(b))
    n_ep = cf.LSF["max_epochs"]
    for ms in model_seeds:
        s = seed * 1000 + ms
        oof_ep = np.zeros((n_ep, len(train_seg)))
        for itr, iva in folds:                                    # same inner folds as the linear branch
            fit = train_seg[np.isin(g_tr, subjects[itr])]
            pos = np.where(np.isin(g_tr, subjects[iva]))[0]
            _, curve = lsf.train(X, y_seg, fit, s + 7, n_ep, n_ep, n_ch, n_bands, monitor=train_seg[pos], use_filters=use_filters)
            oof_ep[:, pos] = np.stack(curve)
        e_star = best_column(y_tr, oof_ep.T) + 1                  # epochs: best pooled inner out-of-fold AUROC
        t0 = time.perf_counter()
        net, _ = lsf.train(X, y_seg, train_seg, s + 11, n_ep, e_star, n_ch, n_bands, use_filters=use_filters)
        t1 = time.perf_counter()
        z_mlp = lsf.logits(net, X, test_seg)
        R.extra.setdefault("refit_seconds", []).append(t1 - t0)
        R.extra.setdefault("infer_ms_per_segment", []).append(1e3 * (time.perf_counter() - t1) / max(len(test_seg), 1))
        lam = one_se_lambda(y_tr, g_tr, oof_lin, oof_ep[e_star - 1])
        R.z_mlp.append(z_mlp)
        R.z.append((1 - lam) * z_lin + lam * z_mlp)
        R.lam.append(lam)
        R.epoch.append(e_star)
        R.n_params = lsf.n_parameters(net)
        if keep_models:
            R.extra.setdefault("nets", []).append(net)
    return R


def fit_fold(cond: dict, Lsub: np.ndarray, train_subjects: np.ndarray, test_subjects: np.ndarray, covariates, seed: int,
             device: str, model_seeds=cf.MODEL_SEEDS, bands=BANDS5, use_filters: bool = True, keep_models: bool = False) -> FoldResult:
    """TPRNet on one fold of one condition. cond: output of data.condition(); Lsub: geometry.subject_log_means()."""
    seg_sub, y = cond["seg_sub"], cond["y"]
    X, sd, model = shared_healthy_tangent(cond["cov"], seg_sub, y, cond["demo"], Lsub, train_subjects, covariates, device, bands)
    train_seg = np.where(np.isin(seg_sub, train_subjects))[0]
    test_seg = np.where(np.isin(seg_sub, test_subjects))[0]
    R = fit_branches(X, train_seg, test_seg, y[seg_sub], seg_sub, len(cond["channels"]), len(bands), seed,
                     model_seeds, use_filters, keep_models)
    R.n_params += X.shape[1] + 1
    R.covariate_model = model
    R.extra.update(scale=sd.cpu().numpy())
    if keep_models:
        R.extra["X"] = X
    return R
