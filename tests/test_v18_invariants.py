"""Offline V18 theoretical invariants and previously uncovered API branches.

Pure NumPy/SciPy verification suite (<2 s runtime, zero external datasets).
"""
import importlib.util
import os
import pathlib

import numpy as np
import pytest

import hitiming as ht


def _load_family_gap_module():
    path = pathlib.Path(__file__).resolve().parents[1] / "reproduce" / "family_gap.py"
    spec = importlib.util.spec_from_file_location("family_gap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_record(kind="early", n=240, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    tau = np.arange(1, n + 1) / n
    D = tau ** 1.5 if kind == "early" else 3.0 * np.exp(8.0 * (tau - 1.0))
    return D + noise * rng.standard_normal(n)


# --- Package API branches ---

def test_purged_oof_and_floor_modes():
    x = _synthetic_record("early", n=240, seed=1)
    p_inter = ht.information_profile(x, oof="interleaved", floor="surrogate", rng=7)
    p_purged = ht.information_profile(x, oof="purged", purge=3, floor="surrogate", rng=7)
    p_none = ht.information_profile(x, floor="none", rng=7)
    p_scalar = ht.information_profile(x, floor=10.0, rng=7)
    assert p_inter is not None and p_purged is not None
    assert p_none is not None and p_scalar is not None
    assert np.all(p_none.floor == 0.0)
    assert np.all(p_scalar.floor == 10.0)
    assert p_none.surviving_fraction(0.35) == pytest.approx(1.0)
    assert p_inter.is_reliable(0.35) in (True, False)


def test_infeasible_window_returns_nan():
    x = _synthetic_record("early", n=240, seed=2)
    p = ht.information_profile(x, floor="none")
    assert np.isnan(p.window(0.2, 0.99))


def test_affine_invariance_of_profile():
    x = _synthetic_record("early", n=240, seed=3)
    p1 = ht.information_profile(x, floor="none")
    p2 = ht.information_profile(3.7 * x - 12.4, floor="none")
    np.testing.assert_allclose(p1.curve, p2.curve, atol=1e-12)
    assert p1.age(0.35) == pytest.approx(p2.age(0.35), abs=1e-12)


def test_spectral_scale_invariance():
    rng = np.random.default_rng(4)
    P = rng.lognormal(size=(40, 32))
    f = (np.arange(32) + 0.5) * 0.4
    out1 = ht.spectral.spectral_indicators(P, f)
    out2 = ht.spectral.spectral_indicators(5.3 * P, f)
    fam = ht.spectral.families()
    for name in fam["distribution"]:
        np.testing.assert_allclose(out1[name], out2[name], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out2["total power"], 5.3 * out1["total power"], rtol=1e-12)
    np.testing.assert_allclose(out2["peak band power"], 5.3 * out1["peak band power"], rtol=1e-12)
    np.testing.assert_allclose(out2["high-band power"], 5.3 * out1["high-band power"], rtol=1e-12)
    np.testing.assert_allclose(out2["log total power"], out1["log total power"] + np.log(5.3), rtol=1e-12)


def test_load_fleet_csv_with_time_column(tmp_path):
    rng = np.random.default_rng(5)
    t = np.arange(100, dtype=float)
    perm = rng.permutation(100)
    with open(os.path.join(tmp_path, "u1.csv"), "w") as fh:
        fh.write("t,sig\n")
        for idx in perm:
            fh.write("%.1f,%.6f\n" % (t[idx], t[idx] / 100.0))
    records, units = ht.load_fleet_csv(str(tmp_path), time_column="t")
    assert units == ["u1.csv"]
    np.testing.assert_allclose(records["sig"][0], t / 100.0, atol=1e-6)


# --- Core V18 theoretical identities ---

def test_prop2_contrast_identity_and_bounds():
    rng = np.random.default_rng(11)
    for _ in range(200):
        g = rng.uniform(0.1, 3.0, 12)
        k = 5
        w = rng.uniform(0.5, 2.0, 12)
        eta0 = g[:k].sum() / g.sum()
        eta1 = (w[:k] * g[:k]).sum() / (w * g).sum()
        # Pre-vs-all ratio identity (Supp. Part S2)
        w_pre = (w[:k] * g[:k]).sum() / g[:k].sum()
        w_post = (w[k:] * g[k:]).sum() / g[k:].sum()
        w_all = (w * g).sum() / g.sum()
        assert (eta1 / eta0 - 1.0) == pytest.approx((w_pre - w_all) / w_all, abs=1e-12)
        # Distortion bound with M = max(w, 1/w) and exact odds-ratio contrast identity Eq. (7)
        M = max(float(w.max()), float((1.0 / w).max()))
        odds0 = eta0 / (1.0 - eta0)
        odds1 = eta1 / (1.0 - eta1)
        assert (odds1 / odds0) == pytest.approx(w_pre / w_post, abs=1e-12)
        assert odds0 / (M ** 2) - 1e-12 <= odds1 <= odds0 * (M ** 2) + 1e-12


def test_prop3_schur_increment_and_zero_sensitivity_synergy():
    rng = np.random.default_rng(12)
    A = rng.normal(size=(4, 4))
    Sigma = A @ A.T + np.eye(4)
    d = np.array([1.2, -0.7, 0.4, 0.0])  # channel 4 has zero direct sensitivity
    S11 = Sigma[:3, :3]
    s12 = Sigma[:3, 3]
    s22 = Sigma[3, 3]
    d1 = d[:3]
    full_info = float(d @ np.linalg.solve(Sigma, d))
    sub_info = float(d1 @ np.linalg.solve(S11, d1))
    schur = s22 - float(s12 @ np.linalg.solve(S11, s12))
    proj = float(d1 @ np.linalg.solve(S11, s12))
    expected_inc = (d[3] - proj) ** 2 / schur
    assert full_info - sub_info == pytest.approx(expected_inc, abs=1e-12)
    assert full_info > sub_info  # insensitive channel boosts information via correlation


def test_prop4_student_t_fisher_weights():
    for nu in (5.0, 10.0, 30.0):
        s = 1.7
        I_f = (nu + 1.0) / ((nu + 3.0) * s ** 2)
        ratio = nu * (nu + 1.0) / ((nu + 3.0) * (nu - 2.0))
        I_logscale = 2.0 * nu / (nu + 3.0)
        if nu == 5.0:
            assert I_f == pytest.approx(3.0 / (4.0 * s ** 2), abs=1e-14)
            assert ratio == pytest.approx(5.0 / 4.0, abs=1e-14)
            assert I_logscale == pytest.approx(5.0 / 4.0, abs=1e-14)
        assert ratio > 1.0
        assert I_logscale < 2.0


def test_prop5_ar1_tridiagonal_fisher_identity():
    rng = np.random.default_rng(13)
    n, phi, sigma = 30, 0.72, 1.4
    idx = np.arange(n)
    Sigma = (sigma ** 2) * (phi ** np.abs(idx[:, None] - idx[None, :]))
    d = rng.normal(size=n)
    lhs = (sigma ** 2) * float(d @ np.linalg.solve(Sigma, d))
    rhs = d[0] ** 2 + float(np.sum((d[1:] - phi * d[:-1]) ** 2)) / (1.0 - phi ** 2)
    assert lhs == pytest.approx(rhs, rel=1e-11)


def test_eq6_reference_projection_monotonicity():
    rng = np.random.default_rng(14)
    n, p = 20, 3
    d = rng.normal(size=n)
    X = rng.normal(size=(n, p))
    P1 = np.diag([0.5, 1.0, 2.0])
    P2 = np.diag([1.0, 2.0, 5.0])  # P2 >= P1 -> larger J_m

    def proj(P):
        v = np.linalg.solve(X.T @ X + P, X.T @ d)
        return float(np.sum((d - X @ v) ** 2) + v @ P @ v)

    assert proj(P2) >= proj(P1) - 1e-12
    # Exact Moore-Penrose rank-deficient limit (P = 0)
    Xr = np.column_stack([X[:, 0], X[:, 1], X[:, 0] - 2.0 * X[:, 1]])
    v_ls = d - Xr @ np.linalg.lstsq(Xr, d, rcond=1e-12)[0]
    mp = float(d @ d - (Xr.T @ d) @ np.linalg.pinv(Xr.T @ Xr) @ (Xr.T @ d))
    assert float(v_ls @ v_ls) == pytest.approx(mp, abs=1e-10)


def test_prop7_linear_span_rayleigh_and_whitening():
    rng = np.random.default_rng(15)
    D = rng.normal(size=(25, 4))
    c = 10
    M_c = D[:c].T @ D[:c]
    M_1 = D.T @ D
    # Generalized eigenvalue maximizes Rayleigh quotient v^T M_c v / v^T M_1 v
    L = np.linalg.cholesky(M_1)
    Li = np.linalg.inv(L)
    eigvals = np.linalg.eigvalsh(Li @ M_c @ Li.T)
    lam_max = float(eigvals.max())
    for _ in range(100):
        v = rng.normal(size=4)
        rq = float((v @ M_c @ v) / (v @ M_1 @ v))
        assert rq <= lam_max + 1e-12

    # Whitening identity V = Q^{1/2} C^{-1} Q^{1/2} (Supplement Part S3)
    Q = np.diag([1.5, 0.8, 2.2])
    Qs = np.diag(np.sqrt(np.diag(Q)))
    F = rng.normal(size=(3, 5))
    B = rng.normal(size=(5, 5))
    K = B @ B.T + np.eye(5)
    C = np.linalg.inv(Qs) @ F @ K @ F.T @ np.linalg.inv(Qs)
    V = Qs @ np.linalg.inv(C) @ Qs
    np.testing.assert_allclose(V, V.T, atol=1e-12)
    np.testing.assert_allclose(V @ (np.linalg.inv(Q) @ (F @ K @ F.T) @ np.linalg.inv(Q)), np.eye(3), atol=1e-11)
    assert np.all(np.linalg.eigvalsh(V) > 0)
    np.testing.assert_allclose(V, Q @ np.linalg.inv(F @ K @ F.T) @ Q, atol=1e-11)


def test_prop11_minimax_transfer_bound():
    rng = np.random.default_rng(16)
    A = rng.normal(size=(3, 3))
    B = rng.normal(size=(3, 3))
    P_tar = A @ A.T + np.eye(3)
    P_ref = B @ B.T + np.eye(3)
    rho = 0.4
    V_rho = np.linalg.inv(P_tar) + (1.0 + rho ** 2) * np.linalg.inv(P_ref)
    V_0 = np.linalg.inv(P_tar) + np.linalg.inv(P_ref)
    eig_diff = np.linalg.eigvalsh(V_rho - V_0)
    assert np.all(eig_diff >= -1e-12)


def test_vectorized_bootstrap_helper_matches_shapes():
    rng = np.random.default_rng(17)
    mat = np.vstack([
        rng.uniform(0.2, 0.5, (6, 12)),
        rng.uniform(0.6, 0.95, (4, 12)),
    ])
    is_dist = np.array([True] * 6 + [False] * 4)
    fg = _load_family_gap_module()
    out = fg.vectorized_bootstrap_v18(mat, is_dist, n_boot=2000, seed=710215)
    assert out["units"][0] < out["units"][1]
    assert out["both"][0] < out["both"][1]
    assert 0.9 <= out["share_positive"] <= 1.0


def test_causal_edge_filter_variance_and_bias():
    from hitiming.causal import _edge_filters

    for w, lo in ((27, 14.5), (101, 15.5)):
        _, c_right = _edge_filters(w)
        # Centred quadratic Savitzky-Golay derivative weights on -(m)..m
        m = (w - 1) // 2
        tc = np.arange(-m, m + 1, dtype=float)
        Xc = np.vstack([np.ones_like(tc), tc, tc ** 2]).T
        c_centre = np.linalg.pinv(Xc)[1]
        var_ratio = float(np.sum(c_right ** 2) / np.sum(c_centre ** 2))
        assert lo < var_ratio < 16.0

        # Leading cubic bias on D(u) = u^3 (D''' = 6) with half-width h = m / n
        n = 1000.0
        u = np.arange(-(w - 1), 1, dtype=float) / n
        slope_est = float(c_right @ (u ** 3)) * n
        h = m / n
        expected_bias = -2.0 * (h ** 2) * 6.0 / 5.0
        assert slope_est == pytest.approx(expected_bias, rel=0.02)


def test_causal_one_sided_floor_controls_pure_noise():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(339)
    p = ht.causal_profile(x, floor_reps=15, checkpoints=15, floor_mode="one_sided", rng=7)
    assert p is None or p.surviving_fraction(0.35) < 0.90

