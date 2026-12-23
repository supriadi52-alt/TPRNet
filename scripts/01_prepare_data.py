"""Step 1: cohorts, preprocessing, segments and band covariances.

Writes <output>/01_data/<TASK>.npz (covariances, segment-to-subject index, labels, age and sex) and two tables:
retention.csv (clean segments per class and condition) and recordings.csv (every recording, with the reason when it
was not used). With --raw, also stores the raw 4-s segments that the deep baselines read.
"""
import argparse
import time

import numpy as np

from tprnet import config as cf
from tprnet.data import build_cohort, list_husm, list_tdbrain

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--tasks", nargs="+", default=["TDBRAIN", "HUSM"])
ap.add_argument("--raw", action="store_true", help="also store raw segments for the deep baselines (step 3)")
args = ap.parse_args()
cfg = cf.load_config(args.config)
out = cfg.step_dir("01_data")

for task in args.tasks:
    t0 = time.time()
    if task == "TDBRAIN":
        labels, files, demo = list_tdbrain(cfg.data["TDBRAIN"], cfg.data["TDBRAIN_participants"])
    elif task == "HUSM":
        labels, files, demo = list_husm(cfg.data["HUSM"])
    else:
        raise ValueError(task)
    D, info = build_cohort(task, labels, files, demo, cfg.n_jobs, keep_raw=args.raw)
    np.savez(out / f"{task}.npz", **D)
    info.to_csv(out / f"{task}_recordings.csv", index=False)
    used = set(D["subj"])
    r = info[info.subject.isin(used)].groupby(["label", "condition"])[["kept", "total"]].sum().reset_index()
    r["kept_pct"] = (100 * r.kept / r.total).round(1)
    r.to_csv(out / f"{task}_retention.csv", index=False)
    n1 = int(D["y"].sum())
    print(f"{task}: {len(D['y'])} subjects (MDD {n1}, healthy {len(D['y']) - n1}), "
          + ", ".join(f"{c} {len(D[f'{c}_seg_sub'])} segments" for c in cf.CONDITIONS) + f"; {time.time() - t0:.0f} s")
