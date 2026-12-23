"""Protocol constants of the article and the run configuration.

Every value below was fixed before the final runs; the article reports results obtained with exactly these settings.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# ---------------------------------------------------------------- recording protocol
CH19 = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2"]
CH26 = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "FC3", "FCZ", "FC4", "T7", "C3", "CZ", "C4", "T8",
        "CP3", "CPZ", "CP4", "P7", "P3", "PZ", "P4", "P8", "O1", "OZ", "O2"]
CHANNELS = {"TDBRAIN": CH26, "HUSM": CH19}
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}        # old 10-20 names
CONDITIONS = ("EC", "EO")

FS = 250.0                 # Hz after resampling
L_FREQ, H_FREQ = 0.5, 45.0  # band-pass (Hz)
LINE_FREQ = 50.0           # notch at the line frequency and its harmonics below Nyquist
SEG_SEC = 4.0              # non-overlapping segments (s)
CROP_SEC = 2.0             # discarded at the start of each recording (s)
PTP_UV = 500.0             # a segment is rejected if any channel exceeds this peak-to-peak amplitude (uV)
MIN_SEGMENTS = 5           # a subject needs at least this many clean segments in every condition
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}

# ---------------------------------------------------------------- evaluation
SPLIT_SEED = 2026          # stratified subject-wise 10-fold split (TDBRAIN)
N_FOLDS = 10
FOLD_SCHEME = {"TDBRAIN": "kfold", "HUSM": "loso"}
MODEL_SEEDS = (0, 1, 2, 3, 4)
INNER_K = 3                # inner subject-wise folds for every choice made on the training subjects
N_BOOT = 2000

# ---------------------------------------------------------------- linear branch
C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
LBFGS_ITERS = 300

# ---------------------------------------------------------------- nonlinear branch (learned spatial filters + MLP)
LSF = dict(K=64, hidden=64, emb=64, drop=0.6, lr=3e-3, wd=1e-3, bs=256, max_epochs=50, clip=5.0)

# ---------------------------------------------------------------- capacity
LAMBDA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

# ---------------------------------------------------------------- normalisation reference
COVARIATES = {"TDBRAIN": ("age", "sex"), "HUSM": ()}   # HUSM: mean of the healthy training subjects


@dataclass
class RunConfig:
    """Paths and options read from config.yaml (see config.example.yaml)."""
    data: dict = field(default_factory=dict)
    output: str = "outputs"
    device: str = "auto"
    n_jobs: int = -1
    quick: bool = False

    @property
    def out(self) -> Path:
        return Path(self.output)

    def step_dir(self, name: str) -> Path:
        p = self.out / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def torch_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"


def load_config(path: str | os.PathLike) -> RunConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base = path.resolve().parent
    data = {k: str((base / v).resolve()) if v and not os.path.isabs(str(v)) else v for k, v in (raw.get("data") or {}).items()}
    out = raw.get("output", "outputs")
    out = str((base / out).resolve()) if not os.path.isabs(out) else out
    return RunConfig(data=data, output=out, device=raw.get("device", "auto"), n_jobs=int(raw.get("n_jobs", -1)),
                     quick=bool(raw.get("quick", False)))
