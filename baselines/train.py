"""Training of one deep baseline on one fold and model seed, and the convex baselines (MDM, TS+LR).

Validation subjects: 10% of the training subjects of each class (at least one), drawn with
default_rng(split + 100 * fold); identical for every model. Deep models select their epoch on these subjects;
convex models train on all training subjects.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .models import HP, build_model, classwise_augmentation

TRAIN = dict(max_epochs=100, patience=15, clip=5.0)
DSAI_TRAIN = dict(epochs=30, lr=1e-4, wd=1e-4, batch=128)


def validation_split(train_subjects: np.ndarray, y: np.ndarray, split: int, fold: int, frac: float = 0.1):
    rng = np.random.default_rng(split + 100 * fold)
    val = []
    for c in np.unique(y):
        s = rng.permutation(train_subjects[y[train_subjects] == c])
        val += list(s[:max(1, int(round(frac * len(s))))])
    val = np.sort(np.array(val, dtype=int))
    return np.setdiff1d(train_subjects, val), val


def make_input(R: torch.Tensor, idx_fit: np.ndarray, mode: str, dev):
    """Input scaling from training segments only."""
    sub = torch.as_tensor(idx_fit[::7], device=dev)
    if mode == "global_scale":
        sc = float(R[sub].float().std())
        return lambda idx: R[idx].float() / sc
    if mode == "channel_standardise":
        Xs = R[sub].float()
        mu, sd = Xs.mean((0, 2)).view(1, -1, 1), Xs.std((0, 2)).view(1, -1, 1).clamp_min(1e-6)
        return lambda idx: (R[idx].float() - mu) / sd
    if mode == "dsai_zscore":                                         # DSAINet: per-channel z-score over all training samples
        s1 = torch.zeros(R.shape[1], device=dev, dtype=torch.float64)
        s2, n = torch.zeros_like(s1), 0
        it = torch.as_tensor(idx_fit, device=dev)
        for i in range(0, len(it), 1024):
            x = R[it[i:i + 1024]].double()
            s1 += x.sum((0, 2)); s2 += (x ** 2).sum((0, 2)); n += x.shape[0] * x.shape[2]
        mu = (s1 / n).float().view(1, -1, 1)
        sd = ((s2 / n - (s1 / n) ** 2).clamp_min(1e-12).sqrt()).float().view(1, -1, 1)
        return lambda idx: (R[idx].float() - mu) / sd
    raise ValueError(mode)


def train_deep(name: str, R: torch.Tensor, y_sub: np.ndarray, seg_sub: np.ndarray, train_s, val_s, test_s,
               fs: float, seed: int, dev, train=TRAIN, dsai=DSAI_TRAIN) -> dict:
    """Returns segment probabilities of the test subjects and the training record."""
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    K = 2
    idx_fit, idx_val, idx_te = (np.where(np.isin(seg_sub, s))[0] for s in (train_s, val_s, test_s))
    yseg = torch.as_tensor(y_sub[seg_sub], device=dev)
    hp = HP[name]
    inp = make_input(R, idx_fit, hp["input"], dev)
    model = build_model(name, R.shape[-2], R.shape[-1], fs, K).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    is_dsai = name == "DSAINet"
    if is_dsai:
        opt = torch.optim.Adam(model.parameters(), lr=dsai["lr"], weight_decay=dsai["wd"])
        bs, n_ep, sched = dsai["batch"], dsai["epochs"], None
    else:
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if p.requires_grad:
                (no_decay if any(k in n for k in hp.get("no_decay", [])) else decay).append(p)
        groups = [dict(params=decay, weight_decay=hp["wd"]), dict(params=no_decay, weight_decay=0.0)]
        opt = torch.optim.SGD(groups, lr=hp["lr"]) if hp["optimizer"] == "sgd" else torch.optim.Adam(groups, lr=hp["lr"])
        bs, n_ep = hp["bs"], train["max_epochs"]
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.25, patience=5, min_lr=1e-5) \
            if hp.get("scheduler") == "plateau_train_loss" else None
    cnt = np.bincount(y_sub[seg_sub[idx_fit]], minlength=K).astype(float)
    cw = None if is_dsai else torch.tensor(len(idx_fit) / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    yv = y_sub[seg_sub[idx_val]]

    def predict(idx):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                out.append(torch.softmax(model(inp(torch.as_tensor(idx[i:i + 256], device=dev))).float(), 1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, K))

    best, best_loss, best_state, best_ep, bad = -1.0, float("inf"), None, 0, 0
    fit_t = torch.as_tensor(idx_fit, device=dev)
    nb = math.ceil(len(idx_fit) / bs)
    t0 = time.time()
    for ep in range(n_ep):
        model.train()
        perm = fit_t[torch.randperm(len(fit_t), device=dev)]
        ep_loss, ep_n = 0.0, 0
        for i in range(nb):
            tgt = perm[i * bs:(i + 1) * bs]
            if len(tgt) < 2:
                continue
            xb, yb = inp(tgt), yseg[tgt]
            if is_dsai:
                xa, yb = classwise_augmentation(xb[:, None], yb, 8)
                xb = xa[:, 0]
            loss = F.cross_entropy(model(xb), yb, weight=cw)
            if not torch.isfinite(loss):
                opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
                opt.zero_grad(); continue
            if not is_dsai:
                nn.utils.clip_grad_norm_(params, train["clip"])
            opt.step()
            if hasattr(model, "max_norm"):
                model.max_norm()
            ep_loss += float(loss.detach()) * len(tgt); ep_n += len(tgt)
        if sched is not None and ep_n:
            sched.step(ep_loss / ep_n)
        pv = predict(idx_val)
        if is_dsai:                         # official rule: validation accuracy, ties broken by validation loss
            acc = float((pv.argmax(1) == yv).mean())
            vl = float(F.nll_loss(torch.log(torch.as_tensor(pv).clamp_min(1e-12)), torch.as_tensor(yv)))
            if acc > best or (acc == best and vl < best_loss):
                best, best_loss, best_ep, best_state = acc, vl, ep + 1, copy.deepcopy(model.state_dict())
        else:                               # validation segment AUROC, early stopping
            auc = roc_auc_score(yv, pv[:, 1]) if np.isfinite(pv).all() and len(np.unique(yv)) > 1 else 0.0
            if auc > best:
                best, bad, best_ep = auc, 0, ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= train["patience"]:
                break
    train_s = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    t1 = time.time()
    p_te = predict(idx_te)
    return dict(seg=idx_te, p=p_te[:, 1].astype(np.float32), best_epoch=best_ep, val_metric=best, train_seconds=train_s,
                infer_ms=1000 * (time.time() - t1) / max(len(idx_te), 1), n_params=sum(p.numel() for p in params))


# ---------------------------------------------------------------- convex baselines
def _eig(A, f):
    A = 0.5 * (A + A.mT)
    L, U = torch.linalg.eigh(A)
    return (U * f(L).unsqueeze(-2)) @ U.mT


def karcher_mean(C: torch.Tensor, iters: int = 30, tol: float = 1e-7) -> torch.Tensor:
    """AIRM mean by the fixed point, log-Euclidean start."""
    LOG = lambda l: torch.log(torch.clamp(l, min=1e-10))
    M = _eig(_eig(C, LOG).mean(0), torch.exp)
    for _ in range(iters):
        Mh, Mih = _eig(M, lambda l: torch.sqrt(l.clamp_min(1e-10))), _eig(M, lambda l: l.clamp_min(1e-10) ** -0.5)
        T = torch.stack([_eig(Mih @ C[i:i + 4096] @ Mih, LOG).sum(0) for i in range(0, len(C), 4096)]).sum(0) / len(C)
        M = Mh @ _eig(T, torch.exp) @ Mh
        if float(T.norm()) < tol:
            break
    return M


def mdm(cov_tr, y_tr, cov_te):
    """Minimum distance to Riemannian mean (Barachant et al., 2012): softmax of minus squared AIRM distances."""
    out = []
    for c in (0, 1):
        M = karcher_mean(cov_tr[y_tr == c])
        Mih = _eig(M, lambda l: l.clamp_min(1e-10) ** -0.5)
        A = Mih @ cov_te @ Mih
        out.append((torch.log(torch.linalg.eigvalsh(0.5 * (A + A.mT)).clamp_min(1e-10)) ** 2).sum(-1))
    d2 = torch.stack(out, 1)
    return torch.softmax(-d2, 1)[:, 1].cpu().numpy()
