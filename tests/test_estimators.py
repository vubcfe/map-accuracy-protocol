"""Checks of src/estimators.py on synthetic populations with known truth.

1. Strata: core/boundary rules on a small hand-made map.
2. Allocation: sums to n, respects minimum and caps.
3. With one stratum, the stratified estimators reduce to the SRS formulas.
4. Unbiasedness and SE calibration by Monte Carlo: mean estimate close to the truth,
   empirical SD close to the mean estimated SE, 95% coverage close to nominal.
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.estimators import (accuracy_estimates, allocate, domain_accuracy, draw,  # noqa: E402
                            error_matrix, population_accuracy, q_from_disagreement,
                            strata_from_map, Z95)


def test_strata():
    m = np.array([[1, 1, 1, 0],
                  [1, 1, 1, 0],
                  [1, 1, 1, 0],
                  [0, 0, 0, 0]])
    s = strata_from_map(m)
    assert s[0, 0] == 0 and s[1, 1] == 0        # core coffee (corner uses in-grid neighbours only)
    assert s[1, 2] == 2 and s[2, 2] == 2        # touches a 0
    assert s[3, 3] == 2                         # 0 next to a 1 (diagonal) -> boundary
    assert s[0, 3] == 2
    m2 = np.zeros((3, 3), int)
    assert (strata_from_map(m2) == 1).all()


def test_allocate():
    a = allocate(300, [50000, 30000, 8000], [0.218, 0.218, 0.433], 100)
    assert a.sum() == 300 and (a >= 100).all()
    a = allocate(700, [50000, 30000, 8000], [0.218, 0.218, 0.433], 100)
    assert a.sum() == 700 and (a >= 100).all() and a[0] > a[1]
    a = allocate(100, [50000, 30000, 8000], [0.218, 0.218, 0.433], 33)
    assert a.sum() == 100 and (a >= 33).all()
    a = allocate(300, [50000, 30000, 20], [0.218, 0.218, 0.433], 100)
    assert a[2] == 20 and a.sum() == 300


def test_single_stratum_matches_srs():
    rng = np.random.default_rng(0)
    N = 10000
    mp = rng.integers(0, 2, N)
    rf = np.where(rng.random(N) < 0.85, mp, 1 - mp)
    idx = rng.choice(N, 400, replace=False)
    h = np.zeros(400, int)
    e = accuracy_estimates(h, [N], mp[idx], rf[idx])
    y = (mp[idx] == rf[idx]).astype(float)
    p = y.mean()
    se = np.sqrt((1 - 400 / N) * y.var(ddof=1) / 400)
    assert abs(e["oa"][0] - p) < 1e-12 and abs(e["oa"][1] - se) < 1e-12
    ua = ((mp[idx] == 1) & (rf[idx] == 1)).sum() / (mp[idx] == 1).sum()
    assert abs(e["ua"][0] - ua) < 1e-12


def _synthetic_population(rng, N=60000):
    # spatially structured binary map with errors concentrated on boundaries
    side = int(np.sqrt(N))
    field = rng.random((side // 10, side // 10)) < 0.6
    ref = np.kron(field, np.ones((10, 10), int))[:side, :side]
    mp = ref.copy()
    s = strata_from_map(ref)
    flip = np.where(s == 2, rng.random(ref.shape) < 0.3, rng.random(ref.shape) < 0.03)
    mp[flip] = 1 - mp[flip]
    return mp, ref


def test_monte_carlo_unbiased_and_calibrated():
    rng = np.random.default_rng(1)
    mp2, rf2 = _synthetic_population(rng)
    strata = strata_from_map(mp2).ravel()
    mp, rf = mp2.ravel(), rf2.ravel()
    truth = population_accuracy(mp, rf)
    idx_by = [np.flatnonzero(strata == k) for k in range(3)]
    N_h = [len(i) for i in idx_by]
    n_h = allocate(700, N_h, [0.218, 0.218, 0.433], 100)
    R = 3000
    est = {k: [] for k in truth}
    se = {k: [] for k in truth}
    cov = {k: 0 for k in truth}
    for _ in range(R):
        u, h = draw(rng, idx_by, n_h)
        e = accuracy_estimates(h, N_h, mp[u], rf[u])
        for k, (v, s) in e.items():
            est[k].append(v); se[k].append(s)
            cov[k] += abs(v - truth[k]) <= Z95 * s
    for k in truth:
        m, sd, mse = np.mean(est[k]), np.std(est[k]), np.mean(se[k])
        assert abs(m - truth[k]) < 3 * sd / np.sqrt(R) + 0.002, (k, m, truth[k])
        assert 0.85 < mse / sd < 1.15, (k, mse, sd)
        # Wald intervals undercover slightly when core strata have accuracy near 1 and n_h ~ 100
        # (checked 27/11/2026: n=300 gives 0.92-0.93 with unbiased estimates and calibrated SE);
        # the test uses n=700 and a band that detects implementation errors, not that property.
        assert 0.925 <= cov[k] / R <= 0.97, (k, cov[k] / R)


def test_error_matrix_and_domain():
    rng = np.random.default_rng(3)
    N_h = [5000, 2000, 3000]
    h = np.repeat([0, 1, 2], [80, 60, 60])
    mp = np.where(h == 0, 1, np.where(h == 1, 0, rng.integers(0, 2, len(h))))
    rf = np.where(rng.random(len(h)) < 0.85, mp, 1 - mp)
    P = error_matrix(h, N_h, mp, rf)
    est = accuracy_estimates(h, N_h, mp, rf)
    assert abs(P.sum() - 1) < 1e-12
    assert abs(P[0, 0] + P[1, 1] - est["oa"][0]) < 1e-12          # OA = trace
    assert abs(P[0, 0] / P[0].sum() - est["ua"][0]) < 1e-12       # UA = p11 / p1.
    assert abs(P[0, 0] / P[:, 0].sum() - est["pa"][0]) < 1e-12    # PA = p11 / p.1
    assert abs(P[:, 0].sum() - est["cof"][0]) < 1e-12              # coffee proportion
    # domain estimate with every unit clear-cut equals the full estimate
    d = domain_accuracy(h, N_h, mp, rf, np.ones(len(h), int))
    for q in ("oa", "ua", "pa"):
        assert abs(d[q][0] - est[q][0]) < 1e-12
    assert d["mixed_share"][0] == 0
    # q from disagreement inverts d = 2q(1-q)
    for q in (0.0, 0.04, 0.2):
        assert abs(q_from_disagreement(2 * q * (1 - q)) - q) < 1e-12


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("OK", name)
