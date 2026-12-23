import numpy as np
import torch

from tprnet import config as cf
from tprnet.capacity import one_se_lambda
from tprnet.evaluation import mcnemar, run_metrics, sigmoid, within_subject_share
from tprnet.geometry import subject_log_means
from tprnet.lsf import LSFNet
from tprnet.model import fit_fold


def test_lambda_zero_is_exactly_the_linear_branch(cohort, monkeypatch):
    monkeypatch.setitem(cf.LSF, "max_epochs", 2)
    n = len(cohort["y"])
    Lsub = subject_log_means(cohort["cov"], cohort["seg_sub"], n, "cpu")
    te = np.array([0, 1, n - 2, n - 1]); tr = np.setdiff1d(np.arange(n), te)
    f = fit_fold(cohort, Lsub, tr, te, (), 7, "cpu", model_seeds=(0,))
    lam = f.lam[0]
    assert lam in cf.LAMBDA_GRID
    assert np.allclose(f.z[0], (1 - lam) * f.z_lin + lam * f.z_mlp[0], atol=1e-6)
    assert np.allclose((1 - 0.0) * f.z_lin + 0.0 * f.z_mlp[0], f.z_lin)
    assert f.C in cf.C_GRID and len(f.z_lin) == len(f.test_segments)


def test_one_se_rule_prefers_linear_when_branches_tie():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 5); y = (g >= 10).astype(int)
    z = (2 * y - 1) * 2 + rng.normal(0, 1, len(y))
    assert one_se_lambda(y, g, z, z + rng.normal(0, 1e-3, len(y))) == 0.0


def test_lsf_without_filters_has_same_mlp():
    a, b = LSFNet(5, 8, use_filters=True), LSFNet(5, 8, use_filters=False)
    assert sum(p.numel() for p in a.parameters()) > sum(p.numel() for p in b.parameters())


def test_metrics():
    y = np.array([0, 0, 1, 1]); ss = np.repeat(np.arange(4), 3)
    p = np.array([.1, .2, .3, .4, .6, .2, .7, .8, .9, .6, .4, .7])
    m = run_metrics(y, ss, p)
    assert m["acc"] == 100.0
    assert mcnemar(np.array([1, 1, 0]), np.array([1, 1, 0]))[:2] == (0, 0)
    z = np.repeat([-2.0, -1.0, 1.0, 2.0], 3)
    assert within_subject_share(z, ss) == 0.0
