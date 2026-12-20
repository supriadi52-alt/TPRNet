"""Matrix functions and tangent-space maps.

All maps return segment vectors: the upper triangle of the tangent matrix with off-diagonal entries multiplied by
sqrt(2), band after band (C(C+1)/2 coordinates per band).
"""
from __future__ import annotations

import math

import numpy as np
import torch

BANDS5 = list(range(5))       # indices of the five band covariances (index 5 = broadband)


def eig_fun(A: torch.Tensor, f) -> torch.Tensor:
    """f applied to the eigenvalues of symmetric matrices."""
    A = 0.5 * (A + A.transpose(-1, -2))
    L, U = torch.linalg.eigh(A)
    return (U * f(L).unsqueeze(-2)) @ U.transpose(-1, -2)


def LOG(l):
    return torch.log(torch.clamp(l, min=1e-10))


def INV_SQRT(l):
    return torch.exp(-0.5 * l)        # applied to log-eigenvalues: exp(-L/2) = M^{-1/2}


def chunks(n: int, bs: int = 1024):
    return [slice(i, min(i + bs, n)) for i in range(0, n, bs)]


def vech_index(C: int, device):
    iu = torch.triu_indices(C, C, 0, device=device)
    return iu, torch.where(iu[0] == iu[1], 1.0, math.sqrt(2)).to(device)


def vech(T: torch.Tensor, iu, w) -> torch.Tensor:
    return T[..., iu[0], iu[1]] * w


def unvech(V: torch.Tensor, n: int) -> torch.Tensor:
    """Inverse of vech: (..., n(n+1)/2) -> symmetric (..., n, n)."""
    iu = torch.triu_indices(n, n, device=V.device)
    wv = torch.where(iu[0] == iu[1], 1.0, 2 ** -0.5).to(V.dtype)
    S = torch.zeros(V.shape[:-1] + (n, n), device=V.device, dtype=V.dtype)
    S[..., iu[0], iu[1]] = V * wv
    return S + S.transpose(-1, -2) - torch.diag_embed(torch.diagonal(S, dim1=-2, dim2=-1))


def subject_log_means(cov: np.ndarray, seg_sub: np.ndarray, n_subjects: int, device) -> np.ndarray:
    """Log-Euclidean mean of each subject's segment covariances (log domain), (n_subjects, 6, C, C).

    It uses only the subject's own recording, so it does not depend on the fold.
    """
    C = cov.shape[-1]
    L_sum = np.zeros((n_subjects, cov.shape[1], C, C))
    cnt = np.zeros(n_subjects)
    for sl in chunks(len(seg_sub)):
        L = eig_fun(torch.from_numpy(cov[sl]).to(device).double(), LOG).cpu().numpy()
        np.add.at(L_sum, seg_sub[sl], L)
        np.add.at(cnt, seg_sub[sl], 1)
    return L_sum / cnt[:, None, None, None]


def _whiten_log(cov_sl: torch.Tensor, Mis: torch.Tensor, iu, w) -> torch.Tensor:
    return vech(eig_fun(Mis @ cov_sl @ Mis, LOG), iu, w).flatten(1)


def covariate_design(demo: np.ndarray, ref: np.ndarray, covariates) -> tuple[np.ndarray, str]:
    """Intercept plus standardised covariates (statistics of the reference subjects); missing values -> reference mean."""
    if not covariates:
        return np.ones((len(demo), 1)), "none"
    d = np.asarray(demo, float)[:, :2].copy()
    keep = [j for j in range(2) if np.isfinite(d[ref, j]).any()]
    if not keep:
        return np.ones((len(d), 1)), "none"
    d = d[:, keep]
    for j in range(d.shape[1]):
        d[~np.isfinite(d[:, j]), j] = np.nanmean(d[ref, j])
    mu, sd = d[ref].mean(0), d[ref].std(0) + 1e-9
    return np.concatenate([np.ones((len(d), 1)), (d - mu) / sd], 1), "+".join(["age", "sex"][j] for j in keep)


def shared_healthy_tangent(cov, seg_sub, y, demo, Lsub, train_subjects, covariates, device, bands=BANDS5):
    """Tangent map of TPRNet: one reference for every person, fitted on the healthy training subjects.

    The reference of subject s is exp(D_s B), a log-Euclidean regression of the healthy training subjects' log means
    on the covariates (TDBRAIN: age and sex; without covariates: their log-Euclidean mean). It depends on the test
    person only through the covariates, never through the recording. Coordinates are divided by their standard
    deviation over the healthy training segments and are not centred, so Z = 0 is the covariance expected for a
    healthy peer. Returns (X, scale, covariate model).
    """
    hc = train_subjects[y[train_subjects] == 0]
    C = cov.shape[-1]
    iu, w = vech_index(C, device)
    Ls = torch.from_numpy(Lsub[:, bands]).double().to(device)
    Dm_np, model = covariate_design(demo, hc, covariates)
    Dm = torch.from_numpy(Dm_np).to(device)
    hc_t = torch.from_numpy(hc).to(device)
    coef = torch.linalg.lstsq(Dm[hc_t], Ls[hc_t].reshape(len(hc), -1)).solution
    L_exp = (Dm @ coef).view(Ls.shape)
    L_exp = 0.5 * (L_exp + L_exp.transpose(-1, -2))
    W_sub = eig_fun(L_exp, INV_SQRT).float()                       # M_s^{-1/2} per subject and band
    seg_t = torch.from_numpy(seg_sub).to(device)
    X = torch.cat([vech(eig_fun(W_sub[seg_t[sl]] @ torch.from_numpy(cov[sl][:, bands]).to(device, torch.float32) @ W_sub[seg_t[sl]], LOG), iu, w).flatten(1)
                   for sl in chunks(len(seg_sub))])
    hc_seg = torch.from_numpy(np.where(np.isin(seg_sub, hc))[0]).to(device)
    sd = X[hc_seg].std(0).clamp_min(1e-6)
    return X / sd, sd, model


def population_tangent(cov, seg_sub, Lsub, train_subjects, device, bands=BANDS5):
    """Tangent map at the log-Euclidean mean of all training subjects (filter-bank tangent space, FB-TS)."""
    C = cov.shape[-1]
    iu, w = vech_index(C, device)
    Mis = eig_fun(torch.from_numpy(Lsub[train_subjects][:, bands].mean(0)).float().to(device), INV_SQRT)
    return torch.cat([_whiten_log(torch.from_numpy(cov[sl][:, bands]).to(device, torch.float32), Mis, iu, w) for sl in chunks(len(seg_sub))])


def per_subject_tangent(cov, seg_sub, Lsub, device, bands=BANDS5):
    """Every segment whitened by the log-Euclidean mean of its own subject (Riemannian alignment; requirement R3 test)."""
    C = cov.shape[-1]
    iu, w = vech_index(C, device)
    Mis = eig_fun(torch.from_numpy(Lsub[:, bands]).float().to(device), INV_SQRT)
    out = []
    for sl in chunks(len(seg_sub)):
        Ms = Mis[torch.from_numpy(seg_sub[sl]).to(device)]
        out.append(vech(eig_fun(Ms @ torch.from_numpy(cov[sl][:, bands]).to(device, torch.float32) @ Ms, LOG), iu, w).flatten(1))
    return torch.cat(out)


def compressed_tangent(cov, seg_sub, Lsub, train_subjects, device, bands=BANDS5):
    """Projection to the floor(C/2) leading eigenvectors of the training reference before the logarithm (BiMap-like; R2 test)."""
    C = cov.shape[-1]
    k = C // 2
    iu, w = vech_index(k, device)
    L = torch.from_numpy(Lsub[train_subjects][:, bands].mean(0)).double().to(device)
    ev, U = torch.linalg.eigh(L)
    Wk = U[..., -k:].float()
    Mk = torch.diag_embed(torch.exp(ev[..., -k:]).float())
    Mis = eig_fun(Mk, lambda l: torch.exp(-0.5 * torch.log(l)))
    out = []
    for sl in chunks(len(seg_sub)):
        S = Wk.transpose(-1, -2) @ torch.from_numpy(cov[sl][:, bands]).to(device, torch.float32) @ Wk
        out.append(vech(eig_fun(Mis @ S @ Mis, LOG), iu, w).flatten(1))
    return torch.cat(out)


def zscore(X: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    mu, sd = X[rows].mean(0), X[rows].std(0).clamp_min(1e-6)
    return (X - mu) / sd
