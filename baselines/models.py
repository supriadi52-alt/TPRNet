"""Deep baselines: EEGNet, DSAINet (official code) and the Riemannian networks of SPD Learn.

Architectures and optimiser settings follow the original publications; only the channel count, the number of samples
and the sampling rate come from the data. Every SPD Learn model except GREEN gets a fixed 1% trace shrinkage after its
covariance layer (numerical safety on rank-deficient segments).
"""
import math
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import firwin

class FixedShrinkage(nn.Module):
    def __init__(self, a=1e-2):
        super().__init__(); self.a = a

    def forward(self, C):
        n = C.shape[-1]; mu = torch.diagonal(C, dim1=-2, dim2=-1).mean(-1)[..., None, None]
        return (1 - self.a) * C + self.a * mu * torch.eye(n, device=C.device, dtype=C.dtype)


def add_shrinkage(model, a):
    from spd_learn.modules import CovLayer
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, CovLayer):
                setattr(parent, child_name, nn.Sequential(child, FixedShrinkage(a)))
    return model


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., J. Neural Eng. 2018)."""

    def __init__(self, C, T, sfreq, K, F1=8, D=2, F2=16, drop=0.25):
        super().__init__()
        k1, k2 = int(sfreq // 2), int(sfreq // 8)
        self.temporal = nn.Sequential(nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1))
        self.spatial = nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False)
        self.b1 = nn.Sequential(nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.b2 = nn.Sequential(nn.Conv2d(F1 * D, F1 * D, (1, k2), padding=(0, k2 // 2), groups=F1 * D, bias=False),
                                nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n = self.b2(self.b1(self.spatial(self.temporal(torch.zeros(1, 1, C, T))))).numel()
        self.fc = nn.Linear(n, K)

    def max_norm(self):
        with torch.no_grad():
            self.spatial.weight.data = torch.renorm(self.spatial.weight.data, 2, 0, 1.0)
            self.fc.weight.data = torch.renorm(self.fc.weight.data, 2, 0, 0.25)

    def forward(self, x):
        return self.fc(self.b2(self.b1(self.spatial(self.temporal(x[:, None])))).flatten(1))


# ---------------- DSAINet: official model code (Ma et al., DSAINet repository, model/DSAINet.py), copied verbatim ----------------

# -----------------------------
# patch embedding
# -----------------------------
class PatchEmbedding(nn.Module):
    """
    Input : (B, 1, C, T)
    Output: (B, f2, 1, N)
    """
    def __init__(
        self,
        f1=16, kernel_size=64, D=2,
        pooling_size1=4, pooling_size2=8,
        dropout_rate=0.25,
        number_channel=22
    ):
        super().__init__()
        f2 = D * f1
        self.f2 = f2

        self.net = nn.Sequential(
            # (B,1,C,T) -> (B,f1,C,T)
            nn.Conv2d(1, f1, (1, kernel_size), padding="same", bias=False),
            nn.BatchNorm2d(f1),

            # (B,f1,C,T) -> (B,f2,1,T)   (kernel height = C, valid padding collapses C->1)
            nn.Conv2d(f1, f2, (number_channel, 1), groups=f1, padding="valid", bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),

            # (B,f2,1,T) -> (B,f2,1,T1)
            nn.AvgPool2d((1, pooling_size1)),
            nn.Dropout(dropout_rate),

            # (B,f2,1,T1) -> (B,f2,1,T1)
            nn.Conv2d(f2, f2, (1, 16), padding="same", bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),

            # (B,f2,1,T1) -> (B,f2,1,N)
            nn.AvgPool2d((1, pooling_size2)),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B,f2,1,N)

class PositionalEncoding(nn.Module):
    """
    Learnable positional encoding.
    Input/Output: (B, N, E)
    """
    def __init__(self, emb_size: int, length: int = 512, dropout: float = 0.1):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, length, emb_size))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,N,E)
        n = x.shape[1]
        return self.drop(x + self.pe[:, :n, :].to(x.device))

# -----------------------------
# ConvTime layer
# -----------------------------
class ConvTimeLayer(nn.Module):
    """
    Input/Output: (B, E, N)
    - Depthwise Conv1d over N (groups=E)  -> (B,E,N)
    - Pointwise FFN (1x1 conv)            -> (B,E,N)
    - BN + residual (learnable alpha inside the layer)
    """
    def __init__(self, emb_size: int, kernel_size: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dw = nn.Conv1d(
            emb_size, emb_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=emb_size,
            bias=False
        )
        d_ff = expansion * emb_size
        self.pw1 = nn.Conv1d(emb_size, d_ff, 1, groups=4, bias=False)
        self.pw2 = nn.Conv1d(d_ff, emb_size, 1, groups=4, bias=False)
        self.bn = nn.BatchNorm1d(emb_size)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

        # inside-layer residual scaling
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,E,N)
        y = self.act(self.dw(x))     # (B,E,N)
        y = self.act(self.pw1(y))    # (B,4E,N)
        y = self.pw2(y)              # (B,E,N)
        y = self.bn(y)               # (B,E,N)
        y = self.drop(y)
        return x + self.alpha * y    # (B,E,N)

class ConvTimeStack(nn.Module):
    """
    A stack of ConvTimeLayer, one per kernel in kernel_list.

    Input/Output: (B,E,N)
    """
    def __init__(self, emb_size: int, kernel_list: List[int], expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([ConvTimeLayer(emb_size, k, expansion, dropout) for k in kernel_list])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,E,N)
        for layer in self.layers:
            x = layer(x)
        return x


# -----------------------------
# Attention blocks
# -----------------------------
class IntraAttnBlock(nn.Module):
    def __init__(self, emb_size: int, heads: int, dropout: float = 0.1, ffn_expansion: int = 4):
        super().__init__()
        self.mha = nn.MultiheadAttention(emb_size, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.drop = nn.Dropout(dropout)

        d_ff = ffn_expansion * emb_size
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, emb_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,N,E)
        attn_out, _ = self.mha(x, x, x)              # (B,N,E)
        x = self.norm1(x + self.drop(attn_out))      # (B,N,E)
        x = self.norm2(x + self.drop(self.ffn(x)))   # (B,N,E)
        return x

class InterAttnBlock(nn.Module):
    def __init__(self, emb_size, heads, dropout=0.1, ffn_expansion=2):
        super().__init__()
        self.mha = nn.MultiheadAttention(emb_size, heads, dropout=dropout, batch_first=True)

        self.norm1a = nn.LayerNorm(emb_size)
        self.norm1b = nn.LayerNorm(emb_size)
        self.norm2a = nn.LayerNorm(emb_size)
        self.norm2b = nn.LayerNorm(emb_size)

        self.drop_attn = nn.Dropout(dropout)
        self.drop_ffn  = nn.Dropout(dropout)

        # learnable injection strengths
        self.beta12 = nn.Parameter(torch.tensor(1.0))
        self.beta21 = nn.Parameter(torch.tensor(1.0))

        d_ff = ffn_expansion * emb_size
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, emb_size),
        )

    def forward(self, x1, x2):
        out1, _ = self.mha(x1, x2, x2)
        y1 = self.norm1a(x1 + self.drop_attn(self.beta12 * out1))
        y1 = self.norm1b(y1 + self.drop_ffn(self.ffn(y1)))

        out2, _ = self.mha(x2, x1, x1)
        y2 = self.norm2a(x2 + self.drop_attn(self.beta21 * out2))
        y2 = self.norm2b(y2 + self.drop_ffn(self.ffn(y2)))

        return y1, y2

# -----------------------------
# 2-branch EEG model
# -----------------------------
class DSAINet(nn.Module):
    def __init__(
        self,
        n_classes: int,
        Chans: int,
        Samples: int,
        emb_size: int = 40,
        heads: int = 4,
        attn_depth: int = 1,
        attn_dropout: float = 0.25,

        # patch embedding
        eeg1_f1: int = 16,
        eeg1_kernel_size: int = 64,
        eeg1_D: int = 2,
        eeg1_pooling_size1: int = 4,
        eeg1_pooling_size2: int = 8,
        eeg1_dropout_rate: float = 0.25,

        # branch kernel lists
        branch_1_kernels: Optional[List[int]] = [11, 15],
        branch_2_kernels: Optional[List[int]] = [3, 7],
        conv_expansion: int = 4,
        conv_dropout: float = 0.25,

        # intra-attention
        intra_ffn_expansion: int = 2,
        # inter-attention
        inter_ffn_expansion: int = 2,

        # big residual controls
        big_residual: bool = True,
        big_residual_learnable: bool = True,

        # classifier
        cls_dropout: float = 0.25,
    ):
        super().__init__()

        # defaults requested
        if branch_1_kernels is None:
            branch_1_kernels = [19, 19]
        if branch_2_kernels is None:
            branch_2_kernels = [29, 29]

        self.emb_size = emb_size
        self.attn_depth = attn_depth
        self.big_residual = big_residual

        pos_len = Samples // (eeg1_pooling_size1 * eeg1_pooling_size2)

        # Patch embedding map: (B,1,C,T)->(B,f2,1,N)
        self.patch = PatchEmbedding(
            f1=eeg1_f1, kernel_size=eeg1_kernel_size, D=eeg1_D,
            pooling_size1=eeg1_pooling_size1, pooling_size2=eeg1_pooling_size2,
            dropout_rate=eeg1_dropout_rate, number_channel=Chans
        )
        f2 = eeg1_f1 * eeg1_D

        # tokens: (B,N,f2)->(B,N,E)
        self.proj = nn.Linear(f2, emb_size) if f2 != emb_size else nn.Identity()
        self.pos = PositionalEncoding(emb_size, length=pos_len, dropout=attn_dropout)

        # Two parallel ConvTime stacks (both take the SAME a0 in (B,E,N) form)
        self.branch1 = ConvTimeStack(emb_size, branch_1_kernels, expansion=conv_expansion, dropout=conv_dropout)
        self.branch2 = ConvTimeStack(emb_size, branch_2_kernels, expansion=conv_expansion, dropout=conv_dropout)

        # Big residual scalars
        if big_residual:
            if big_residual_learnable:
                self.alpha1 = nn.Parameter(torch.tensor(1.0))
                self.alpha2 = nn.Parameter(torch.tensor(1.0))
            else:
                # fixed = 1
                self.register_buffer("alpha1", torch.tensor(1.0), persistent=False)
                self.register_buffer("alpha2", torch.tensor(1.0), persistent=False)

        # Intra-attn blocks for each branch (separate)
        self.intra_1 = nn.ModuleList([IntraAttnBlock(emb_size, heads, attn_dropout, intra_ffn_expansion) for _ in range(attn_depth)])
        self.intra_2 = nn.ModuleList([IntraAttnBlock(emb_size, heads, attn_dropout, intra_ffn_expansion) for _ in range(attn_depth)])

        # Inter-attn blocks (symmetric)
        self.inter = nn.ModuleList([InterAttnBlock(emb_size, heads, attn_dropout, inter_ffn_expansion) for _ in range(attn_depth)])

        # Classifier
        self.token_attn = nn.Linear(emb_size, 1)  # shared across branches
        self.classifier = nn.Sequential(
            nn.Dropout(cls_dropout),
            nn.Linear(2 * emb_size, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,1,C,T)
        """
        B = x.shape[0]

        # Patch embedding map: (B,f2,1,N)
        fmap = self.patch(x)

        # a0 tokens: (B,N,E)
        a0 = fmap.squeeze(2).transpose(1, 2)      # (B,N,f2)
        a0 = self.proj(a0)                        # (B,N,E)
        a0 = a0 * math.sqrt(self.emb_size)
        a0 = self.pos(a0)                         # (B,N,E)

        # Parallel ConvTime branches (operate on (B,E,N))
        z0 = a0.transpose(1, 2)                   # (B,E,N)
        a1 = self.branch1(z0).transpose(1, 2)     # (B,N,E)
        a2 = self.branch2(z0).transpose(1, 2)     # (B,N,E)

        # Big residual injection from a0
        if self.big_residual:
            a1 = a1 + self.alpha1 * a0
            a2 = a2 + self.alpha2 * a0

        # Intra-attn + inter-attn
        for i in range(self.attn_depth):
            a1 = self.intra_1[i](a1)               # (B,N,E)
            a2 = self.intra_2[i](a2)               # (B,N,E)
            a1, a2 = self.inter[i](a1, a2)         # (B,N,E), (B,N,E)

        # Token attention pooling + classification
        x = torch.stack([a1, a2], dim=1)          # (B,2,N,E)
        w = torch.softmax(self.token_attn(x).squeeze(-1), dim=2)  # (B,2,N)
        pooled = (x * w.unsqueeze(-1)).sum(dim=2)  # (B,2,E)

        feat = pooled.reshape(B, -1)              # (B,2E) = 80 when E=40
        return self.classifier(feat)
# ---------------- end of DSAINet code ----------------


class DSAIWrap(nn.Module):
    def __init__(self, K, C, T):
        super().__init__()
        self.net = DSAINet(n_classes=K, Chans=C, Samples=T, emb_size=40, heads=4, attn_depth=1, attn_dropout=0.25, eeg1_f1=16, eeg1_kernel_size=64,
                           eeg1_D=2, eeg1_pooling_size1=4, eeg1_pooling_size2=8, eeg1_dropout_rate=0.25, branch_1_kernels=[11, 15],
                           branch_2_kernels=[3, 7], conv_expansion=4, conv_dropout=0.25, intra_ffn_expansion=2, inter_ffn_expansion=2,
                           big_residual=True, big_residual_learnable=True, cls_dropout=0.25)

    def forward(self, x):
        return self.net(x[:, None])


def classwise_augmentation(data, label, n_segments=8):
    """DSAINet utils/util.py: class-wise segmentation and reconstruction (training batches only), verbatim logic."""
    B, _, C, T = data.shape; classes = torch.unique(label); n_classes = int(classes.numel())
    if n_classes == 0:
        return data, label
    n_aug = B // n_classes; seg_len = T // n_segments
    if n_aug == 0 or seg_len == 0:
        return data, label
    aug_d, aug_l = [], []
    for cls in classes:
        cls_data = data.index_select(0, (label == cls).nonzero(as_tuple=True)[0]); Nc = cls_data.shape[0]
        if Nc == 0:
            continue
        rand_idx = torch.randint(0, Nc, (n_aug, n_segments), device=data.device); tmp = torch.zeros((n_aug, 1, C, T), device=data.device, dtype=data.dtype)
        for seg in range(n_segments):
            s0, s1 = seg * seg_len, min((seg + 1) * seg_len, T)
            if s0 >= T:
                break
            tmp[..., s0:s1] = cls_data.index_select(0, rand_idx[:, seg])[..., s0:s1]
        aug_d.append(tmp); aug_l.append(torch.full((n_aug,), int(cls), device=data.device, dtype=label.dtype))
    if not aug_d:
        return data, label
    ad, al = torch.cat(aug_d), torch.cat(aug_l); perm = torch.randperm(ad.shape[0], device=data.device)
    return torch.cat([data, ad[perm]]), torch.cat([label, al[perm]])


class FilterBank(nn.Module):
    """9 bands of 4 Hz (4-40 Hz) as in Tensor-CSPNet; linear-phase FIR applied with centred padding (zero phase)."""

    def __init__(self, fs, bands=None, numtaps=None):
        super().__init__()
        bands = bands or [(4 + 4 * i, 8 + 4 * i) for i in range(9)]; numtaps = numtaps or (int(fs) + 1) | 1
        h = np.stack([firwin(numtaps, [lo, hi], pass_zero=False, fs=fs) for lo, hi in bands])
        self.register_buffer("h", torch.tensor(h, dtype=torch.float32)[:, None, :]); self.nb = len(bands)

    def forward(self, x):                                  # (B, C, T) -> (B, 9, C, T)
        B, C, T = x.shape; pad = self.h.shape[-1] // 2
        y = F.conv1d(F.pad(x.reshape(B * C, 1, T), (pad, pad), mode="reflect" if T > pad else "constant"), self.h)
        return y.reshape(B, C, self.nb, T).transpose(1, 2)


class TCSPWrap(nn.Module):
    def __init__(self, C, K, fs):
        super().__init__()
        import spd_learn.models as M
        self.fb = FilterBank(fs)
        self.net = add_shrinkage(M.TensorCSPNet(n_chans=C, n_outputs=K, n_patches=4, n_freqs=9, dims=(C, 36, 36, C)), 1e-2)

    def forward(self, x):
        return self.net(self.fb(x))


HP = {
    "SPDNet": dict(input="global_scale", optimizer="sgd", lr=1e-2, wd=0.0, bs=30),
    "TSMNet": dict(input="global_scale", optimizer="adam", lr=1e-3, wd=1e-4, bs=50, no_decay=["spdnet.0.", "spdbnorm."]),
    "MAtt": dict(input="global_scale", optimizer="adam", lr=5e-4, wd=1e-1, bs=128),
    "PhaseSPDNet": dict(input="global_scale", optimizer="adam", lr=1e-3, wd=0.0, bs=64),
    "GREEN": dict(input="global_scale", optimizer="adam", lr=1e-1, wd=1e-5, bs=128, scheduler="plateau_train_loss"),
    "EEGSPDNet": dict(input="global_scale", optimizer="adam", lr=1e-3, wd=0.0, bs=64),
    "TensorCSPNet": dict(input="global_scale", optimizer="adam", lr=1e-3, wd=0.0, bs=32),
    "EEGNet": dict(input="channel_standardise", optimizer="adam", lr=1e-3, wd=0.0, bs=16),
    "DSAINet": dict(input="dsai_zscore"),
}


def build_model(name, C, T, fs, K):
    if name == "EEGNet":
        return EEGNet(C, T, fs, K)
    if name == "DSAINet":
        return DSAIWrap(K, C, T)
    if name == "TensorCSPNet":
        return TCSPWrap(C, K, fs)
    import spd_learn.models as M
    if name == "SPDNet":
        return add_shrinkage(M.SPDNet(input_type="raw", n_chans=C, n_outputs=K, subspacedim=min(16, C), threshold=1e-4), 1e-2)
    if name == "PhaseSPDNet":
        return add_shrinkage(M.PhaseSPDNet(n_chans=C, n_outputs=K, order=2, lag=5, subspacedim=C * 2 // 2, threshold=1e-4), 1e-2)
    if name == "TSMNet":
        return add_shrinkage(M.TSMNet(n_chans=C, n_outputs=K, n_temp_filters=4, temp_kernel_length=25, n_spatiotemp_filters=40,
                                      n_bimap_filters=20, reeig_threshold=1e-4), 1e-2)
    if name == "MAtt":
        return add_shrinkage(M.MAtt(n_patches=3, n_chans=C, n_outputs=K), 1e-2)
    if name == "EEGSPDNet":
        return add_shrinkage(M.EEGSPDNet(n_chans=C, n_outputs=K, n_filters=8, bimap_sizes=(2, 3), filter_time_length=25), 1e-2)
    if name == "GREEN":
        return M.Green(n_outputs=K, n_chans=C, sfreq=int(fs), n_freqs_init=10, kernel_width_s=2.0, conv_stride=5, oct_min=0.0, oct_max=5.5,
                       dropout=0.333, hidden_dim=(64, 32), bi_out=(C - 1,), logref="logeuclid")
    raise ValueError(name)
