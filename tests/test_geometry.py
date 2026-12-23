import numpy as np
import torch

from tprnet.geometry import (INV_SQRT, LOG, compressed_tangent, eig_fun, shared_healthy_tangent, subject_log_means,
                             unvech, vech, vech_index)


def test_vech_roundtrip_preserves_frobenius_inner_product():
    rng = np.random.default_rng(1)
    A = torch.from_numpy(rng.standard_normal((5, 5))); A = A + A.T
    B = torch.from_numpy(rng.standard_normal((5, 5))); B = B + B.T
    iu, w = vech_index(5, "cpu")
    a, b = vech(A, iu, w.double()), vech(B, iu, w.double())
    assert torch.allclose(unvech(a, 5), A)
    assert torch.isclose(a @ b, (A * B).sum())


def test_inverse_square_root_whitens():
    """INV_SQRT acts on a log-matrix: exp(-log(M)/2) = M^{-1/2}. Eigenvalues >= 30 are kept (regression test for the
    compression-before-log variant, where the inverse square root was once applied to M instead of log M)."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((6, 40)); M = torch.from_numpy(X @ X.T / 40 + 30 * np.eye(6))
    W = eig_fun(eig_fun(M, LOG), INV_SQRT)
    assert torch.allclose(W @ M @ W, torch.eye(6, dtype=M.dtype), atol=1e-8)


def test_shared_reference_centres_healthy_training_subjects(cohort):
    n = len(cohort["y"])
    Lsub = subject_log_means(cohort["cov"], cohort["seg_sub"], n, "cpu")
    train = np.arange(n)
    X, sd, _ = shared_healthy_tangent(cohort["cov"], cohort["seg_sub"], cohort["y"], cohort["demo"], Lsub, train, (), "cpu")
    healthy = np.isin(cohort["seg_sub"], np.where(cohort["y"] == 0)[0])
    m_h = X[torch.from_numpy(healthy)].mean(0)
    m_p = X[torch.from_numpy(~healthy)].mean(0)
    assert X.shape[1] == 5 * 8 * 9 // 2
    assert m_h.abs().mean() < 0.5 * m_p.abs().mean()           # the reference sits in the healthy group


def test_compressed_tangent_is_finite(cohort):
    n = len(cohort["y"])
    Lsub = subject_log_means(cohort["cov"], cohort["seg_sub"], n, "cpu")
    X = compressed_tangent(cohort["cov"], cohort["seg_sub"], Lsub, np.arange(n), "cpu")
    assert torch.isfinite(X).all() and X.std() > 0
