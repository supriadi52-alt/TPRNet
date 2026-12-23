"""End-to-end check of steps 2 and 4-6 on a small synthetic cohort (no EEG data needed, a few minutes on a CPU).

    python scripts/smoke_test.py --out /tmp/tprnet_smoke

Writes two synthetic cohorts named TDBRAIN (40 subjects, 10-fold) and HUSM (16 subjects, LOSO) in the format of
step 1, then runs the TPRNet rows, the subsampling, the analyses and the figures with quick settings. The numbers
mean nothing; the run only shows that every step executes and writes its files.
"""
import argparse
import pathlib
import subprocess
import sys

import numpy as np
import yaml

CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4"]


def synthetic(n_sub, seed):
    rng = np.random.default_rng(seed)
    C, m = len(CH), 12
    y = np.repeat([0, 1], n_sub // 2)
    D = dict(channels=np.array(CH), subj=np.array([f"s{i:03d}" for i in range(n_sub)]), y=y.astype(np.int64),
             demo=np.column_stack([rng.uniform(20, 70, n_sub), rng.integers(0, 2, n_sub)]).astype(float))
    for c in ("EC", "EO"):
        covs, ss = [], []
        for s in range(n_sub):
            A = rng.standard_normal((C, 2 * C)); base = A @ A.T / (2 * C) + 0.1 * np.eye(C)
            if y[s]:
                base[0, 1] = base[1, 0] = base[0, 1] + 0.3 * np.sqrt(base[0, 0] * base[1, 1])
            L = np.linalg.cholesky(base + 0.2 * np.eye(C))
            for _ in range(m):
                B = rng.standard_normal((6, C, 4 * C))
                covs.append(L @ (B @ B.transpose(0, 2, 1) / (4 * C)) @ L.T); ss.append(s)
        D[f"{c}_cov"] = np.stack(covs); D[f"{c}_seg_sub"] = np.array(ss)
    return D


ap = argparse.ArgumentParser()
ap.add_argument("--out", default="smoke_outputs")
args = ap.parse_args()
root = pathlib.Path(args.out).resolve()
(root / "01_data").mkdir(parents=True, exist_ok=True)
np.savez(root / "01_data" / "TDBRAIN.npz", **synthetic(40, 0))
np.savez(root / "01_data" / "HUSM.npz", **synthetic(16, 1))
cfg = root / "config.yaml"
cfg.write_text(yaml.safe_dump(dict(data={}, output=str(root), device="cpu", n_jobs=1, quick=True)))
here = pathlib.Path(__file__).resolve().parent
steps = [["02_run_tprnet.py", "--task", "TDBRAIN", "--rows", "TPRNET", "FBTSLR", "P1", "P2", "NOGAMMA", "NOLSF", "TSLR"],
         ["02_run_tprnet.py", "--task", "HUSM", "--rows", "TPRNET", "FBTSLR", "P1", "P2"],
         ["04_subsampling.py", "--sizes", "16", "24", "--draws", "1"],
         ["05_analyses.py"],
         ["06_figures.py"]]
for st in steps:
    print(">>", " ".join(st), flush=True)
    subprocess.run([sys.executable, str(here / st[0]), "--config", str(cfg), *st[1:]], check=True)
print("smoke test passed; outputs in", root)
