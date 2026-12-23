"""Step 5: the article's tables and analyses from the outputs of steps 2-4.

Writes CSV files to <output>/05_tables:
  main_<TASK>.csv          subject-level results of TPRNet and the baselines (Tables 2-3), paired tests against TPRNet
  capacity_cells.csv       subject accuracy and AUROC of every TPRNet row and variant per cell (Tables 6-8)
  capacity.csv             mean over the four cells and maximum regret against the better fixed branch (Table 6)
  diagnostics.csv          within-subject logit share rho_w and d' of the subject means
  coordinate_type.csv      linear models on electrode log-variances (power) and Fisher-z correlations (coupling) (Table 5)
  conditions.csv           transfer between EC and EO (linear branch) and EC+EO fusion of TPRNet (Table 9)
  lambda.csv               share of fits with lambda = 0
  patterns.csv             five largest coupling patterns per band (Fig. 5a) and band attribution
  cost.csv                 parameters, time per outer fold, inference time per segment (Table 4)
  fold_tests.csv           fold-wise corrected resampled t tests on TDBRAIN (Tables 6-8)
"""
import argparse
import glob
import pickle

import numpy as np
import pandas as pd
import torch

from tprnet import config as cf
from tprnet.data import condition, load_cohort
from tprnet.evaluation import (bootstrap_ci, corrected_t, dprime, holm, mcnemar, outer_folds, paired_difference_ci,
                               run_metrics, sigmoid, subject_probability, within_subject_share)
from tprnet.geometry import shared_healthy_tangent, subject_log_means, unvech, zscore
from tprnet.linear import fit_linear_branch
from tprnet.variants import power_coupling_features

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--tasks", nargs="+", default=["TDBRAIN", "HUSM"])
ap.add_argument("--skip-refits", action="store_true", help="skip the analyses that refit linear models (Tables 5 and 9)")
args = ap.parse_args()
cfg = cf.load_config(args.config)
dev = cfg.torch_device
out = cfg.step_dir("05_tables")
fmt = lambda v: f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else f"{np.mean(v):.2f}"
CAP, REP, DIAG, LAM, COORD, COND, PAT, COST = [], [], [], [], [], [], [], []

for task in args.tasks:
    D = load_cohort(cfg.out / "01_data" / f"{task}.npz")
    y, n = D["y"], len(D["y"])
    folds = outer_folds(y, cf.FOLD_SCHEME[task])
    res = [pickle.load(open(cfg.out / "02_tprnet" / "results" / f"{task}__f{k}.pkl", "rb")) for k in range(len(folds))]

    def seg_logits(c, row):
        """Full-cohort segment logits, one array per model seed."""
        ss = D[f"{c}_seg_sub"]
        n_rep = len(res[0][c][row]["z"])
        Z = np.full((n_rep, len(ss)), np.nan)
        for r in res:
            for i in range(n_rep):
                Z[i, r[c]["test_segments"]] = r[c][row]["z"][i]
        return Z

    def baseline_probs(c, model):
        files = sorted(glob.glob(str(cfg.out / "03_baselines" / "results" / f"{model}__{task}_{c}__f*__m*.npz")))
        if not files:
            return None
        seeds = sorted({int(f.split("__m")[1][:-4]) for f in files})
        P = np.full((len(seeds), len(D[f"{c}_seg_sub"])), np.nan)
        for f in files:
            z = np.load(f)
            P[seeds.index(int(f.split("__m")[1][:-4])), z["seg"]] = z["p"]
        return None if np.isnan(P).any() else P

    cell_acc = {}
    main_rows = []
    for c in cf.CONDITIONS:
        ss = D[f"{c}_seg_sub"]
        P = {row: sigmoid(seg_logits(c, row)) for row in ("TPRNET", "LINEAR", "NONLINEAR", "FBTSLR", "P1", "P2", "NOGAMMA", "NOLSF", "TSLR")
             if row in res[0][c]}
        for m in ("MDM", "SPDNet", "EEGNet", "TSMNet", "MAtt", "PhaseSPDNet", "GREEN", "DSAINet"):
            p = baseline_probs(c, m)
            if p is not None:
                P[m] = p
        ref_ok = (subject_probability(P["TPRNET"].mean(0), ss, n) >= 0.5) == y
        for row, PP in P.items():
            mets = pd.DataFrame([run_metrics(y, ss, p) for p in PP])
            ok = (subject_probability(PP.mean(0), ss, n) >= 0.5) == y
            lo, hi = bootstrap_ci(ok.astype(float))
            r = dict(task=task, condition=c, model=row, seeds=len(PP), **{k: fmt(mets[k]) for k in mets}, ci95=f"[{lo:.1f}, {hi:.1f}]")
            if row != "TPRNET":
                up, down, p_mc = mcnemar(ref_ok, ok)
                d, dl, dh = paired_difference_ci(ref_ok, ok)
                r.update(diff=round(d, 2), diff_ci95=f"[{dl:.1f}, {dh:.1f}]", tprnet_up=up, tprnet_down=down,
                         p_mcnemar=round(p_mc, 4) if task == "TDBRAIN" else "")
            main_rows.append(r)
            cell_acc[(c, row)] = (mets.acc.mean(), mets.auroc.mean())
        for row in ("TPRNET", "LINEAR", "FBTSLR", "P1", "P2", "NONLINEAR"):
            if row in P:
                pm = np.clip(P[row].mean(0), 1e-6, 1 - 1e-6); z = np.log(pm / (1 - pm))
                DIAG.append(dict(task=task, condition=c, row=row, rho_w=round(within_subject_share(z, ss), 4), d_prime=round(dprime(z, ss, y), 3)))
        COST.append(dict(task=task, condition=c, parameters=res[0][c]["TPRNET"]["n_params"],
                         fold_seconds=round(float(np.mean([r[c]["TPRNET"].get("fold_seconds", np.nan) for r in res])), 1),
                         infer_ms_per_segment=round(float(np.mean([np.mean(r[c]["TPRNET"].get("infer_ms_per_segment", [np.nan])) for r in res])), 4)))
        lams = [l for r in res for l in r[c]["TPRNET"]["lam"]]
        LAM.append(dict(task=task, condition=c, fits=len(lams), lambda0_share=round(float(np.mean(np.array(lams) == 0)), 3),
                        mean_lambda=round(float(np.mean(lams)), 3)))
        if task == "TDBRAIN":                                        # fold-wise segment accuracy, corrected resampled t
            for a, b in (("TPRNET", "LINEAR"), ("TPRNET", "NONLINEAR"), ("P1", "FBTSLR"), ("P2", "FBTSLR"), ("NOGAMMA", "TPRNET")):
                if a in P and b in P:
                    pa, pb = P[a].mean(0), P[b].mean(0)
                    d = [100 * (((pa[np.isin(ss, te)] >= 0.5) == y[ss[np.isin(ss, te)]]).mean()
                                - ((pb[np.isin(ss, te)] >= 0.5) == y[ss[np.isin(ss, te)]]).mean()) for _, te in folds]
                    REP.append(dict(task=task, condition=c, comparison=f"{a} - {b}", folds_up=int(np.sum(np.array(d) > 0)),
                                    folds_down=int(np.sum(np.array(d) < 0)), p_corrected_t=corrected_t(d)))
    pd.DataFrame(main_rows).to_csv(out / f"main_{task}.csv", index=False)
    for c in cf.CONDITIONS:
        for row in ("TPRNET", "NONLINEAR", "LINEAR", "FBTSLR", "P1", "P2", "NOGAMMA", "NOLSF", "TSLR"):
            if (c, row) in cell_acc:
                CAP.append(dict(task=task, condition=c, row=row, acc=round(cell_acc[(c, row)][0], 2), auroc=round(cell_acc[(c, row)][1], 2)))

    # attribution: five largest coupling patterns per band (eyes closed), band shares
    for c in cf.CONDITIONS:
        pat = np.mean([r[c]["xai"]["pattern"] for r in res], 0).reshape(5, -1)
        C = len(D["channels"])
        for b, band in enumerate(cf.BANDS):
            M = unvech(torch.from_numpy(pat[b]), C).numpy()
            pairs = sorted(((abs(M[i, j]), M[i, j], i, j) for i in range(C) for j in range(i + 1, C)), reverse=True)[:5]
            for rank, (_, v, i, j) in enumerate(pairs):
                PAT.append(dict(task=task, condition=c, band=band, rank=rank + 1, pair=f"{D['channels'][i]}-{D['channels'][j]}", pattern=round(float(v), 3)))
            att = np.concatenate([r[c]["xai"]["attribution"] for r in res])
            PAT.append(dict(task=task, condition=c, band=band, rank=0, pair="abs attribution share",
                            pattern=round(float(np.abs(att[:, b]).sum() / np.abs(att).sum()), 3)))

    if args.skip_refits:
        continue
    # coordinate type and EC/EO transfer: linear models refitted on the same folds
    conds = {c: condition(D, c) for c in cf.CONDITIONS}
    Lsub = {c: subject_log_means(conds[c]["cov"], conds[c]["seg_sub"], n, dev) for c in cf.CONDITIONS}
    trans = {(a, b): np.full(n, np.nan) for a in cf.CONDITIONS for b in cf.CONDITIONS}
    coord = {(c, f): np.full(n, np.nan) for c in cf.CONDITIONS for f in ("power", "coupling")}
    feats = {c: power_coupling_features(conds[c]["cov"], dev) for c in cf.CONDITIONS}
    for k, (tr, te) in enumerate(folds):
        seed = cf.SPLIT_SEED * 100 + k
        X = {c: shared_healthy_tangent(conds[c]["cov"], conds[c]["seg_sub"], y, conds[c]["demo"], Lsub[c], tr, cf.COVARIATES[task], dev)[0]
             for c in cf.CONDITIONS}
        for a in cf.CONDITIONS:
            ss = conds[a]["seg_sub"]
            trs = np.where(np.isin(ss, tr))[0]
            w, b0, _, _, _ = fit_linear_branch(X[a][torch.from_numpy(trs).to(dev)], y[ss[trs]], ss[trs], seed)
            for bc in cf.CONDITIONS:
                sb = conds[bc]["seg_sub"]
                tes = np.where(np.isin(sb, te))[0]
                p = pd.Series(sigmoid((X[bc][torch.from_numpy(tes).to(dev)] @ w + b0).cpu().numpy())).groupby(sb[tes]).mean()
                trans[(a, bc)][p.index.to_numpy()] = p.to_numpy()
            tes = np.where(np.isin(ss, te))[0]
            for name, F_ in zip(("power", "coupling"), feats[a]):
                Xz = zscore(F_, torch.from_numpy(trs).to(dev))
                w, b0, _, _, _ = fit_linear_branch(Xz[torch.from_numpy(trs).to(dev)], y[ss[trs]], ss[trs], seed)
                p = pd.Series(sigmoid((Xz[torch.from_numpy(tes).to(dev)] @ w + b0).cpu().numpy())).groupby(ss[tes]).mean()
                coord[(a, name)][p.index.to_numpy()] = p.to_numpy()
        del X
    from sklearn.metrics import roc_auc_score
    for (a, b), p in trans.items():
        COND.append(dict(task=task, train=a, test=b, subject_acc=round(100 * ((p >= 0.5) == y).mean(), 2)))
    pf = np.mean([np.mean([subject_probability(sigmoid(z), D[f"{c}_seg_sub"], n) for z in seg_logits(c, "TPRNET")], 0) for c in cf.CONDITIONS], 0)
    COND.append(dict(task=task, train="EC+EO (TPRNet, mean probability)", test="", subject_acc=round(100 * ((pf >= 0.5) == y).mean(), 2)))
    for (c, name), p in coord.items():
        COORD.append(dict(task=task, condition=c, features=name, dims=int(feats[c][0 if name == "power" else 1].shape[1]),
                          subject_acc=round(100 * ((p >= 0.5) == y).mean(), 2), subject_auroc=round(100 * roc_auc_score(y, p), 2)))

cap = pd.DataFrame(CAP)
if len(cap):
    piv = cap.pivot_table(index="row", columns=["task", "condition"], values="acc")
    fixed = piv.loc[[r for r in ("LINEAR", "NONLINEAR") if r in piv.index]]
    regret = (fixed.max(axis=0) - piv).clip(lower=0)
    summ = pd.DataFrame(dict(mean_acc=piv.mean(axis=1).round(2), max_regret=regret.max(axis=1).round(2)))
    cap.to_csv(out / "capacity_cells.csv", index=False)
    summ.to_csv(out / "capacity.csv")
for name, tab in (("fold_tests", REP), ("diagnostics", DIAG), ("lambda", LAM), ("coordinate_type", COORD), ("conditions", COND), ("patterns", PAT), ("cost", COST)):
    if tab:
        pd.DataFrame(tab).to_csv(out / f"{name}.csv", index=False)
print("tables written to", out)
