"""Attribution: activation pattern (Haufe et al., 2014), integrated gradients from Z = 0, band occlusion, embedding axis."""
from __future__ import annotations

import numpy as np
import torch

from .geometry import chunks


def activation_pattern(Xtr: torch.Tensor, z_train: torch.Tensor) -> np.ndarray:
    """cov(X, z) / var(z) of the training segments: the forward model of a linear decision function."""
    Xc = Xtr - Xtr.mean(0)
    return ((Xc.T @ (z_train - z_train.mean())) / len(z_train) / z_train.var().clamp_min(1e-12)).cpu().numpy()


def integrated_gradients(net, Xte: torch.Tensor, n_bands: int, steps: int = 32):
    """Per-band integrated gradients of the nonlinear branch logit from the baseline Z = 0 (midpoint rule)."""
    net.eval()
    out = []
    for sl in chunks(len(Xte), 512):
        x = Xte[sl]
        g = torch.zeros_like(x)
        for k in range(1, steps + 1):
            xi = ((k - 0.5) / steps * x).detach().requires_grad_(True)
            o = net(xi)
            g += torch.autograd.grad((o[:, 1] - o[:, 0]).sum(), xi)[0]
        out.append((x * g / steps).view(len(x), n_bands, -1).sum(-1).detach())
    with torch.no_grad():
        o0 = net(torch.zeros(1, Xte.shape[1], device=Xte.device))
    return torch.cat(out).cpu().numpy(), float(o0[0, 1] - o0[0, 0])


def blended_attribution(net, Xte, w_lin, b_lin, lam, z, n_bands):
    """Per-band attribution and occlusion of the TPRNet logit (linear part exact, nonlinear part by integrated gradients)."""
    d_b = Xte.shape[1] // n_bands
    lin_b = (Xte * w_lin).view(len(Xte), n_bands, d_b).sum(-1).cpu().numpy()
    ig, f0 = integrated_gradients(net, Xte, n_bands)
    att = (1 - lam) * lin_b + lam * ig
    err = float(np.abs(att.sum(1) - (z - ((1 - lam) * b_lin + lam * f0))).max())
    occ = np.zeros((len(Xte), n_bands))
    net.eval()
    for b in range(n_bands):
        Xo = Xte.clone()
        Xo[:, b * d_b:(b + 1) * d_b] = 0
        with torch.no_grad():
            oo = net(Xo)
            zo = (1 - lam) * (Xo @ w_lin + b_lin).cpu().numpy() + lam * (oo[:, 1] - oo[:, 0]).cpu().numpy()
        occ[:, b] = z - zo
    return att, occ, err


def embedding_axis(Xtr: torch.Tensor, Xte: torch.Tensor, w: torch.Tensor) -> np.ndarray:
    """Test coordinates on the first principal axis of the training features orthogonal to the decision direction w."""
    u = w / w.norm().clamp_min(1e-12)
    mu = Xtr.mean(0)
    R = Xtr - mu
    R = R - (R @ u)[:, None] * u[None]
    _, _, V = torch.pca_lowrank(R, q=2, center=False)
    v = V[:, 0]
    v = v * torch.sign(v.sum() + 1e-12)
    return ((Xte - mu) @ v).cpu().numpy()
