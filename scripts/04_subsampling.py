"""Step 4: capacity and number of subjects (Fig. 3).

TPRNet on random stratified subsets of 56, 88 and 150 TDBRAIN subjects (five subsets each, stratified 10-fold
cross-validation within every subset, model seed 0), eyes closed. Writes <output>/04_subsampling/draws.csv with the
subject accuracy of the linear branch, the nonlinear branch and TPRNet and the share of fits with lambda = 0.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from tprnet import config as cf
from tprnet.data import condition, load_cohort
from tprnet.evaluation import sigmoid, subject_probability
from tprnet.geometry import subject_log_means
from tprnet.model import fit_fold

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--sizes", nargs="+", type=int, default=[56, 88, 150])
ap.add_argument("--draws", type=int, default=5)
ap.add_argument("--condition", default="EC")
args = ap.parse_args()
cfg = cf.load_config(args.config)
if cfg.quick:
    cf.LSF["max_epochs"] = 4
dev = cfg.torch_device
out = cfg.step_dir("04_subsampling")
D = load_cohort(cfg.out / "01_data" / "TDBRAIN.npz")
E = condition(D, args.condition)
y = D["y"]
Lsub_all = subject_log_means(E["cov"], E["seg_sub"], len(y), dev)
rows = []


def draw_subset(y, n, r):
    """Stratified subset of n subjects (draw r), as in the article's runs."""
    rng = np.random.default_rng(7000 + 100 * n + r)
    n1 = int(round(n * y.mean()))
    return np.sort(np.concatenate([rng.choice(np.where(y == 1)[0], n1, replace=False),
                                   rng.choice(np.where(y == 0)[0], n - n1, replace=False)]))


for n in args.sizes:
    for r in range(args.draws):
        idx = draw_subset(y, n, r)
        keep = np.isin(E["seg_sub"], idx)
        sub = dict(cov=E["cov"][keep], seg_sub=np.searchsorted(idx, E["seg_sub"][keep]), y=y[idx], demo=E["demo"][idx],
                   channels=E["channels"])
        Lsub = Lsub_all[idx]
        ys = y[idx]
        folds = StratifiedKFold(min(10, int(np.bincount(ys).min())), shuffle=True, random_state=cf.SPLIT_SEED + r).split(np.zeros(len(ys)), ys)
        z = {k: np.full(len(sub["seg_sub"]), np.nan) for k in ("lin", "mlp", "tpr")}
        lam = []
        for k, (tr, te) in enumerate(folds):
            f = fit_fold(sub, Lsub, tr, te, cf.COVARIATES["TDBRAIN"], cf.SPLIT_SEED * 100 + k, dev, model_seeds=(0,))
            z["lin"][f.test_segments] = f.z_lin
            z["mlp"][f.test_segments] = f.z_mlp[0]
            z["tpr"][f.test_segments] = f.z[0]
            lam.append(f.lam[0])
        acc = {k: 100 * ((subject_probability(sigmoid(v), sub["seg_sub"], len(idx)) >= 0.5) == ys).mean() for k, v in z.items()}
        rows.append(dict(N=n, draw=r, linear=acc["lin"], nonlinear=acc["mlp"], tprnet=acc["tpr"],
                         lambda0_share=float(np.mean(np.array(lam) == 0))))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(out / "draws.csv", index=False)
