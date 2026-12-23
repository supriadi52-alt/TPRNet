import numpy as np
import pytest


def random_spd(rng, n, C, scale=1.0):
    A = rng.standard_normal((n, C, 2 * C))
    return scale * A @ A.transpose(0, 2, 1) / (2 * C) + 1e-3 * np.eye(C)


def make_cohort():
    """Small synthetic cohort: 40 subjects, 8 channels, 6 covariances per segment (5 bands + broadband), 12 segments
    per subject. Patients have a stronger coupling between channels 0 and 1 in every band (a trait-like effect)."""
    rng = np.random.default_rng(0)
    n_sub, C, m = 40, 8, 12
    y = np.repeat([0, 1], n_sub // 2)
    covs, ss = [], []
    for s in range(n_sub):
        base = random_spd(rng, 1, C, scale=rng.uniform(0.7, 1.3))[0]           # subject nuisance
        if y[s]:
            base[0, 1] = base[1, 0] = base[0, 1] + 0.4 * np.sqrt(base[0, 0] * base[1, 1])
            base = base + 0.5 * np.eye(C)
        L = np.linalg.cholesky(base)
        seg = np.stack([[L @ random_spd(rng, 1, C)[0] @ L.T for _ in range(6)] for _ in range(m)])
        covs.append(seg); ss += [s] * m
    demo = np.column_stack([rng.uniform(20, 70, n_sub), rng.integers(0, 2, n_sub)])
    return dict(cov=np.concatenate(covs).astype(np.float32), seg_sub=np.array(ss), y=y, demo=demo,
                channels=np.array([f"E{i}" for i in range(C)]))


@pytest.fixture(scope="session")
def cohort():
    return make_cohort()
