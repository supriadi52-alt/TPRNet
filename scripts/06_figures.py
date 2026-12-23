"""Step 6: Figs. 3-5 of the article from the outputs of steps 2, 4 and 5 (no model is trained here).

Fig. 3  capacity and number of subjects (04_subsampling/draws.csv and the full-cohort runs)
Fig. 4  test segments of TDBRAIN (EC): out-of-fold logit vs. the first principal axis orthogonal to the decision direction
Fig. 5  activation pattern, eyes closed: (a) TDBRAIN coupling, five largest pairs per band; (b) HUSM power per band
Figs. 1-2 (principle, architecture) are drawn by figures/make_figs.py.
"""
import argparse
import pickle

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from tprnet import config as cf  # noqa: E402
from tprnet.data import load_cohort  # noqa: E402
from tprnet.evaluation import dprime, outer_folds, sigmoid, subject_probability, within_subject_share  # noqa: E402
from tprnet.geometry import unvech  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42})
C_MDD, C_HC = "#c0392b", "#1f5fa8"
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
args = ap.parse_args()
cfg = cf.load_config(args.config)
out = cfg.step_dir("06_figures")


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def results(task):
    D = load_cohort(cfg.out / "01_data" / f"{task}.npz")
    k = len(outer_folds(D["y"], cf.FOLD_SCHEME[task]))
    return D, [pickle.load(open(cfg.out / "02_tprnet" / "results" / f"{task}__f{i}.pkl", "rb")) for i in range(k)]


TD, RTD = results("TDBRAIN")
HU, RHU = results("HUSM")


def full_acc(D, R, c, row):
    ss = D[f"{c}_seg_sub"]
    accs = []
    for i in range(len(R[0][c][row]["z"])):
        z = np.full(len(ss), np.nan)
        for r in R:
            z[r[c]["test_segments"]] = r[c][row]["z"][i]
        accs.append(100 * ((subject_probability(sigmoid(z), ss, len(D["y"])) >= 0.5) == D["y"]).mean())
    return np.mean(accs)


# ---------------------------------------------------------------- Fig. 3
S = pd.read_csv(cfg.out / "04_subsampling" / "draws.csv")
g = S.groupby("N")
lam0 = lambda R, c: np.mean([l == 0 for r in R for l in r[c]["TPRNET"]["lam"]])
N = list(g.groups) + [len(TD["y"])]
mean = {k: list(g[k].mean()) + [full_acc(TD, RTD, "EC", row)] for k, row in (("linear", "LINEAR"), ("nonlinear", "NONLINEAR"), ("tprnet", "TPRNET"))}
sd = {k: list(g[k].std()) + [0.0] for k in mean}
share = list(g["lambda0_share"].mean()) + [lam0(RTD, "EC")]
x = np.arange(len(N))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
for (k, lab, c, mk), dx in zip([("linear", "Linear branch ($\\lambda=0$)", "#8c8c8c", "s"), ("nonlinear", "Nonlinear branch ($\\lambda=1$)", "#d48a1e", "^"),
                                ("tprnet", "TPRNet", "#2e7d32", "o")], (-0.08, 0, 0.08)):
    a1.errorbar(x + dx, mean[k], yerr=sd[k], color=c, marker=mk, ms=4, lw=1.2, capsize=2, label=lab)
a1.set_xticks(x, [str(n) for n in N]); a1.set_xlabel("Number of subjects"); a1.set_ylabel("Subject accuracy (%)")
a1.legend(frameon=False, loc="lower right"); a1.set_title("(a)", loc="left")
a2.plot(x, share, color="#2e7d32", marker="o", ms=4, lw=1.2, label="TDBRAIN (EC)")
a2.plot([0], [lam0(RHU, "EC")], ls="none", marker="^", ms=6, color="#7d5ba6", label=f"HUSM (EC, {len(HU['y'])} subjects)")
a2.set_xticks(x, [str(n) for n in N]); a2.set_ylim(0, 1); a2.set_xlabel("Number of subjects"); a2.set_ylabel("Share of fits with $\\lambda=0$")
a2.legend(frameon=False, loc="upper right"); a2.set_title("(b)", loc="left")
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); save(fig, "fig_capacity")

# ---------------------------------------------------------------- Fig. 4
ss_all, y_all = TD["EC_seg_sub"], TD["y"]
panels = [("TPRNET", "(a) shared reference"), ("P1", "(b) per-subject reference (R3)"), ("P2", "(c) compression before log (R2)")]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
for ax, (row, title) in zip(axs, panels):
    seg = np.concatenate([r["EC"]["test_segments"] for r in RTD])
    xv = np.concatenate([np.mean(r["EC"][row]["z"], 0) for r in RTD])
    yv = np.concatenate([r["EC"]["embedding"][row] for r in RTD])
    sub, yy = ss_all[seg], y_all[ss_all[seg]]
    rw, dp = within_subject_share(xv, sub), dprime(xv, sub, y_all)
    us = np.unique(sub)
    mu = pd.Series(xv).groupby(sub).mean().to_numpy(); my = pd.Series(yv).groupby(sub).mean().to_numpy(); ys = y_all[us]
    for cls, c, lab in [(0, C_HC, "healthy"), (1, C_MDD, "MDD")]:
        ax.scatter(xv[yy == cls], yv[yy == cls], s=1.5, c=c, alpha=0.12, lw=0, rasterized=True)
        ax.scatter(mu[ys == cls], my[ys == cls], s=9, c=c, edgecolors="white", linewidths=0.3, label=lab)
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set_title(f"{title}\nEC: $d'$ = {dp:.2f}, $\\rho_w$ = {rw:.3f}")
    ax.set_xlabel("out-of-fold logit"); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("orthogonal axis 1"); axs[0].legend(frameon=False, loc="upper left", markerscale=1.5)
fig.tight_layout(); save(fig, "fig_embedding")

# ---------------------------------------------------------------- Fig. 5
import matplotlib.patheffects as pe  # noqa: E402
import mne  # noqa: E402


def head_xy(chs):
    info = mne.create_info([c.replace("FP", "Fp").replace("Z", "z") for c in chs], 250.0, "eeg"); info.set_montage("standard_1020")
    from mne.channels.layout import _find_topomap_coords
    return _find_topomap_coords(info, picks=list(range(len(chs))))


def draw_head(ax, R):
    t = np.linspace(0, 2 * np.pi, 200); ax.plot(R * np.cos(t), R * np.sin(t), color="k", lw=0.8)
    ax.plot(R * np.array([-0.1, 0, 0.1]), R * np.array([0.995, 1.12, 0.995]), color="k", lw=0.8)
    for s in (-1, 1):
        ax.plot(s * R * np.array([0.995, 1.06, 1.06, 0.995]), R * np.array([0.16, 0.12, -0.12, -0.16]), color="k", lw=0.8)
    ax.set_xlim(-1.25 * R, 1.25 * R); ax.set_ylim(-1.2 * R, 1.25 * R); ax.set_aspect("equal"); ax.axis("off")


chs_td = [str(c) for c in TD["channels"]]
pat_td = np.mean([r["EC"]["xai"]["pattern"] for r in RTD], 0).reshape(5, -1)
pat_hu = np.mean([r["EC"]["xai"]["pattern"] for r in RHU], 0).reshape(5, -1)
xy = head_xy(chs_td); C = len(chs_td); RH = 1.05 * np.abs(xy).max()
fig = plt.figure(figsize=(7.0, 3.3)); gs = fig.add_gridspec(2, 6, width_ratios=[1] * 5 + [0.08], hspace=0.25, wspace=0.08)
for b, band in enumerate(["δ", "θ", "α", "β", "γ"]):
    M = unvech(torch.from_numpy(pat_td[b]), C).numpy()
    pairs = sorted(((abs(M[i, j]), M[i, j], i, j) for i in range(C) for j in range(i + 1, C)), reverse=True)[:5]
    amax = max(p[0] for p in pairs)
    ax = fig.add_subplot(gs[0, b]); draw_head(ax, RH); ax.scatter(xy[:, 0], xy[:, 1], s=3, c="#555555", zorder=3)
    for a_, v, i, j in pairs:
        ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=C_MDD if v > 0 else C_HC, ls="-" if v > 0 else (0, (3, 1.5)),
                lw=0.6 + 2.4 * a_ / amax, solid_capstyle="round", dash_capstyle="round", zorder=2)
    for k in sorted({k for _, _, i, j in pairs for k in (i, j)}):
        d = xy[k] - np.array([0.0, 0.1 * RH]); nrm = np.linalg.norm(d); d = d / nrm if nrm > 1e-9 else np.array([0.0, -1.0])
        ax.text(*(xy[k] + 0.12 * RH * d), chs_td[k].replace("FP", "Fp").replace("Z", "z"), fontsize=5, ha="center", va="center", zorder=4,
                path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
    ax.set_title(band)
fig.text(0.02, 0.93, "a", fontweight="bold", fontsize=10)
fig.legend([Line2D([], [], color=C_MDD, lw=1.5), Line2D([], [], color=C_HC, lw=1.5, ls="--")], ["positive (towards MDD)", "negative"],
           loc="upper right", bbox_to_anchor=(0.99, 0.56), frameon=False, ncol=2)
chs_hu = [str(c) for c in HU["channels"]]
info = mne.create_info([c.replace("FP", "Fp").replace("Z", "z") for c in chs_hu], 250.0, "eeg"); info.set_montage("standard_1020")
dg = np.where(np.triu_indices(len(chs_hu))[0] == np.triu_indices(len(chs_hu))[1])[0]
pw = pat_hu[:, dg]; vmax = np.abs(pw).max()
for b in range(5):
    ax = fig.add_subplot(gs[1, b])
    im, _ = mne.viz.plot_topomap(pw[b], info, axes=ax, cmap="RdBu_r", vlim=(-vmax, vmax), show=False, contours=0, sensors=True)
cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 5])); cb.set_label("pattern (a.u.)", fontsize=7)
fig.text(0.02, 0.47, "b", fontweight="bold", fontsize=10)
save(fig, "fig_haufe_ec")
print("figures written to", out)
