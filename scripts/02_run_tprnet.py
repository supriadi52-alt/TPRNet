"""Step 2: TPRNet and its controls on the outer folds (TDBRAIN: stratified 10-fold, split 2026; HUSM: leave-one-subject-out).

Rows written per fold and condition (results/<TASK>__f<k>.pkl):
  TPRNET   TPRNet (one entry per model seed); also LINEAR (lambda = 0) and NONLINEAR (lambda = 1) from the same fits
  FBTSLR   filter-bank tangent space, population reference, tuned C (the linear branch with a population reference)
  P1       reference estimated from each subject's own segments (test of R3)
  P2       projection to floor(C/2) directions before the logarithm (test of R2)
  NOGAMMA  TPRNet without the gamma band (TDBRAIN)
  NOLSF    TPRNet whose nonlinear branch has no learned spatial filters (ablation)
  TSLR     TS+LR baseline (broadband, C = 1)
Every choice (C, epochs, lambda) is made inside the training subjects of the fold. The run is resumable.
"""
import argparse
import pickle
import time

import numpy as np
import torch

from tprnet import config as cf
from tprnet import interpret, variants
from tprnet.data import condition, load_cohort
from tprnet.evaluation import outer_folds
from tprnet.geometry import BANDS5, subject_log_means
from tprnet.model import fit_fold

ROWS = ["TPRNET", "FBTSLR", "P1", "P2", "NOGAMMA", "NOLSF", "TSLR"]
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--task", required=True, choices=["TDBRAIN", "HUSM"])
ap.add_argument("--rows", nargs="+", default=None, help=f"subset of {ROWS}")
ap.add_argument("--redo", action="store_true", help="recompute the given rows even where results exist")
args = ap.parse_args()
cfg = cf.load_config(args.config)
dev = cfg.torch_device
rows = args.rows or (ROWS if args.task == "TDBRAIN" else [r for r in ROWS if r != "NOGAMMA"])
seeds = cf.MODEL_SEEDS[:1] if cfg.quick else cf.MODEL_SEEDS
if cfg.quick:
    cf.LSF["max_epochs"] = 4
out = cfg.step_dir("02_tprnet") / "results"
out.mkdir(exist_ok=True)

D = load_cohort(cfg.out / "01_data" / f"{args.task}.npz")
y = D["y"]
folds = outer_folds(y, cf.FOLD_SCHEME[args.task])
conds = {c: condition(D, c) for c in cf.CONDITIONS}
Lsub = {c: subject_log_means(conds[c]["cov"], conds[c]["seg_sub"], len(y), dev) for c in cf.CONDITIONS}
covariates = cf.COVARIATES[args.task]
t_start = time.time()
for k, (tr, te) in enumerate(folds):
    path = out / f"{args.task}__f{k}.pkl"
    res = pickle.load(open(path, "rb")) if path.exists() else {"test_subjects": te}
    todo = [r for r in rows if args.redo or any(r not in res.get(c, {}) for c in cf.CONDITIONS)]
    if not todo:
        continue
    seed = cf.SPLIT_SEED * 100 + k                                       # seed of the fold (as in the article's runs)
    t0 = time.time()
    for c in cf.CONDITIONS:
        E = conds[c]
        ss = E["seg_sub"]
        trs, tes = np.where(np.isin(ss, tr))[0], np.where(np.isin(ss, te))[0]
        R = res.setdefault(c, {"test_segments": tes})
        if "TPRNET" in todo:
            t_fit = time.time()
            f = fit_fold(E, Lsub[c], tr, te, covariates, seed, dev, seeds, keep_models=True)
            R["TPRNET"] = dict(z=f.z, lam=f.lam, epoch=f.epoch, C=f.C, n_params=f.n_params, covariates=f.covariate_model,
                               fold_seconds=time.time() - t_fit, refit_seconds=f.extra["refit_seconds"],
                               infer_ms_per_segment=f.extra["infer_ms_per_segment"])
            R["LINEAR"] = dict(z=[f.z_lin], C=f.C)
            R["NONLINEAR"] = dict(z=f.z_mlp, epoch=f.epoch)
            X = f.extra["X"]
            Xtr, Xte = X[torch.from_numpy(trs).to(dev)], X[torch.from_numpy(tes).to(dev)]
            w = torch.from_numpy(f.extra["w_lin"]).to(dev)
            pats, atts, occs = [], [], []
            for net, lam, z in zip(f.extra["nets"], f.lam, f.z):
                from tprnet.lsf import logits
                z_tr = (1 - lam) * (Xtr @ w + f.extra["b_lin"]).cpu().numpy() + lam * logits(net, X, trs)
                pats.append(interpret.activation_pattern(Xtr, torch.from_numpy(z_tr).float().to(dev)))
                a, o, _ = interpret.blended_attribution(net, Xte, w, f.extra["b_lin"], lam, z, len(BANDS5))
                atts.append(a); occs.append(o)
            R["xai"] = dict(pattern=np.mean(pats, 0), attribution=np.mean(atts, 0), occlusion=np.mean(occs, 0),
                            w_lin=f.extra["w_lin"], scale=f.extra["scale"])
            R.setdefault("embedding", {})["TPRNET"] = interpret.embedding_axis(Xtr, Xte, w)
            del X, f
        if "FBTSLR" in todo:
            (z, info), _ = variants.fb_ts_lr(E, Lsub[c], tr, trs, tes, seed, dev)
            R["FBTSLR"] = dict(z=[z], **info)
        for row, fn in (("P1", lambda: variants.per_subject_reference(E, Lsub[c], trs, tes, seed, dev)),
                        ("P2", lambda: variants.compression_before_log(E, Lsub[c], tr, trs, tes, seed, dev))):
            if row in todo:
                (z, info), X = fn()
                R[row] = dict(z=[z], C=info["C"])
                w = torch.from_numpy(info["w"]).to(dev)
                R.setdefault("embedding", {})[row] = interpret.embedding_axis(X[torch.from_numpy(trs).to(dev)], X[torch.from_numpy(tes).to(dev)], w)
                del X
        if "NOGAMMA" in todo:
            f = fit_fold(E, Lsub[c], tr, te, covariates, seed, dev, seeds, bands=BANDS5[:-1])
            R["NOGAMMA"] = dict(z=f.z, lam=f.lam, n_params=f.n_params)
        if "NOLSF" in todo:
            f = fit_fold(E, Lsub[c], tr, te, covariates, seed, dev, seeds, use_filters=False)
            R["NOLSF"] = dict(z=f.z, lam=f.lam, n_params=f.n_params, z_nonlinear=f.z_mlp)
        if "TSLR" in todo:
            z, info = variants.ts_lr_broadband(E, Lsub[c], tr, trs, tes, dev)
            R["TSLR"] = dict(z=[z], **info)
    pickle.dump(res, open(path, "wb"))
    el = time.time() - t0
    print(f"{args.task} fold {k + 1}/{len(folds)}: {el:.0f} s" + (f" (projected {el * len(folds) / 60:.0f} min)" if k == 0 else ""), flush=True)
print(f"{args.task}: done in {(time.time() - t_start) / 60:.1f} min")
