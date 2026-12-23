"""Nonlinear branch: learned spatial filters on the tangent matrices, followed by an MLP.

For each band b and filter k, the score is q_bk = u_bk' Z~_b u_bk, where Z~_b is the tangent matrix after a learned
scale and shift of each coordinate and u_bk has unit norm. The scores of all bands feed
FC -> GELU -> Dropout -> FC -> LayerNorm -> FC (2 outputs); the logit is the difference of the two outputs.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as cf
from .geometry import chunks, unvech


class LSFNet(nn.Module):
    def __init__(self, n_bands: int, n_ch: int, K: int = cf.LSF["K"], hidden: int = cf.LSF["hidden"],
                 emb: int = cf.LSF["emb"], drop: float = cf.LSF["drop"], use_filters: bool = True):
        super().__init__()
        self.B, self.n, self.p = n_bands, n_ch, n_ch * (n_ch + 1) // 2
        self.use_filters = use_filters
        self.scale = nn.Parameter(torch.ones(n_bands * self.p))
        self.shift = nn.Parameter(torch.zeros(n_bands * self.p))
        self.drop = nn.Dropout(drop)
        if use_filters:
            self.filters = nn.Parameter(torch.randn(n_bands, K, n_ch) / math.sqrt(n_ch))
            self.bias = nn.Parameter(0.02 * torch.randn(n_bands * K))
            d_in = n_bands * K
        else:                                                # ablation: tangent coordinates enter the MLP directly
            d_in = n_bands * self.p
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, emb), nn.LayerNorm(emb), nn.Linear(emb, 2))

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        z = self.drop(x * self.scale + self.shift)
        if not self.use_filters:
            return z
        Z = unvech(z.view(len(x), self.B, self.p), self.n)
        U = self.filters / self.filters.norm(dim=-1, keepdim=True)
        return torch.einsum("bki,nbij,bkj->nbk", U, Z, U).reshape(len(x), -1) + self.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.scores(x))


# The parameter names of the article's runs were aw, ab, W, bias, mix (same order and shapes).


def logits(model: nn.Module, X: torch.Tensor, idx: np.ndarray) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for sl in chunks(len(idx), 1024):
            o = model(X[torch.from_numpy(idx[sl]).to(X.device)])
            out.append((o[:, 1] - o[:, 0]).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(X: torch.Tensor, y_seg: np.ndarray, fit_idx: np.ndarray, seed: int, sched_epochs: int, n_epochs: int,
          n_ch: int, n_bands: int, monitor: np.ndarray | None = None, use_filters: bool = True):
    """AdamW, one-cycle schedule over sched_epochs, class-weighted cross-entropy, gradient-norm clipping.

    Trains for n_epochs; if monitor (segment indices) is given, returns their logits after every epoch.
    """
    hp = cf.LSF
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))
    dev = X.device
    model = LSFNet(n_bands, n_ch, use_filters=use_filters).to(dev)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["wd"])
    nb = math.ceil(len(fit_idx) / hp["bs"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=max(sched_epochs * nb, 20), pct_start=0.1)
    yf = y_seg[fit_idx]
    n1 = float(yf.sum())
    n0 = len(fit_idx) - n1
    cw = torch.tensor([len(fit_idx) / (2 * n0), len(fit_idx) / (2 * n1)], dtype=torch.float32, device=dev)
    yt = torch.from_numpy(y_seg).to(dev)
    fit_t = torch.from_numpy(fit_idx).to(dev)
    curve = []
    for _ in range(n_epochs):
        model.train()
        perm = fit_t[torch.randperm(len(fit_t), device=dev)]
        for i in range(nb):
            tgt = perm[i * hp["bs"]:(i + 1) * hp["bs"]]
            if len(tgt) < 8:
                continue
            loss = F.cross_entropy(model(X[tgt]), yt[tgt], weight=cw)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, hp["clip"])
            opt.step()
            sched.step()
        if monitor is not None:
            curve.append(logits(model, X, monitor))
    return model, curve


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
