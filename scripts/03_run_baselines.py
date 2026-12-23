"""Step 3: external baselines on the same cohorts, folds and subject decision rule.

Deep models (EEGNet, DSAINet, SPDNet, TSMNet, MAtt, PhaseSPDNet, GREEN) read the raw segments stored by
`01_prepare_data.py --raw`; MDM reads the broadband covariances. TS+LR is computed in step 2. One file per model,
condition, fold and model seed in <output>/03_baselines/results; the run is resumable.
"""
import argparse
import time

import numpy as np
import torch

from tprnet import config as cf
from tprnet.baselines.train import mdm, train_deep, validation_split
from tprnet.data import load_cohort
from tprnet.evaluation import outer_folds

DEEP = ["EEGNet", "DSAINet", "SPDNet", "TSMNet", "MAtt", "PhaseSPDNet", "GREEN"]
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--task", required=True, choices=["TDBRAIN", "HUSM"])
ap.add_argument("--models", nargs="+", default=["MDM"] + DEEP)
args = ap.parse_args()
cfg = cf.load_config(args.config)
dev = torch.device(cfg.torch_device)
seeds = cf.MODEL_SEEDS[:1] if cfg.quick else cf.MODEL_SEEDS
out = cfg.step_dir("03_baselines") / "results"
out.mkdir(exist_ok=True)
D = load_cohort(cfg.out / "01_data" / f"{args.task}.npz")
y = D["y"]
folds = outer_folds(y, cf.FOLD_SCHEME[args.task])
for c in cf.CONDITIONS:
    ss = D[f"{c}_seg_sub"]
    R = torch.from_numpy(D[f"{c}_raw"]).to(dev) if any(m in DEEP for m in args.models) else None
    for model in args.models:
        for ms in ([0] if model == "MDM" else seeds):
            for k, (tr, te) in enumerate(folds):
                path = out / f"{model}__{args.task}_{c}__f{k}__m{ms}.npz"
                if path.exists():
                    continue
                t0 = time.time()
                if model == "MDM":
                    cov = torch.from_numpy(D[f"{c}_cov"][:, 5]).double().to(dev)
                    trs, tes = np.where(np.isin(ss, tr))[0], np.where(np.isin(ss, te))[0]
                    p = mdm(cov[trs], torch.from_numpy(y[ss[trs]]).to(dev), cov[tes])
                    rec = dict(seg=tes, p=p.astype(np.float32))
                else:
                    trn, val = validation_split(tr, y, cf.SPLIT_SEED, k)
                    rec = train_deep(model, R, y, ss, trn, val, te, cf.FS, cf.SPLIT_SEED + 100 * k + 1000 * ms, dev)
                np.savez(path, **rec)
                print(f"{model} {args.task}-{c} seed {ms} fold {k + 1}/{len(folds)}: {time.time() - t0:.0f} s", flush=True)
