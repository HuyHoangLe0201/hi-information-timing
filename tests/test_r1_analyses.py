"""Offline unit tests for reproduce/r1_analyses standalone scripts."""
import importlib.util
import pathlib

import numpy as np
import pytest
from scipy.optimize import approx_fprime

R1_DIR = pathlib.Path(__file__).resolve().parents[1] / "reproduce" / "r1_analyses"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, R1_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reference_projection_pivot_coverage():
    mod = _load("reference_projection_pivot")
    res = mod.run_cubic_pivot_mc(n_trials=400, n_refs=4, sigma=0.05, alt_shift=0.05, seed=123)
    assert res["j_projected"] < res["j_known_offset_removed"]
    assert 0.90 <= res["coverage_exact"] <= 0.99
    assert 0.0 < res["power_alt_exact"] <= 1.0
    assert res["coverage_exact"] >= res["coverage_plugin"] - 0.03


def test_common_level_budget_crossing_and_inf():
    mod = _load("common_level_budget")
    tau = np.array([0.2, 0.5, 0.8, 1.0])
    assert mod.crossing_age(np.array([1.0, 2.0, 3.0, 4.0]), tau, 2.5) == 0.8
    assert not np.isfinite(mod.crossing_age(np.array([1.0, 2.0, 3.0, 4.0]), tau, 10.0))


def test_joint_ar_t5_gradient_and_reversal():
    mod = _load("joint_ar_t5_likelihood")
    rng = np.random.default_rng(7)
    n, p = 80, 2
    y_all = rng.standard_normal(n + p)
    x = np.arange(1, n + p + 1, dtype=float) / (n + p)
    B, _ = mod.bernstein_cubic_basis(x)
    H = mod.spline_hat_basis(x, 5)
    y = y_all[p:]
    Y_lag = np.stack([y_all[p - k:n + p - k] for k in range(1, p + 1)], axis=1)
    B_lag = np.stack([B[p - k:n + p - k] for k in range(1, p + 1)], axis=1)
    par = rng.normal(scale=0.25, size=4 + p + 5)

    _, grad = mod.conditional_t5_nll(par, y, Y_lag, H[p:], B[p:], B_lag)
    num_grad = approx_fprime(par, lambda w: mod.conditional_t5_nll(w, y, Y_lag, H[p:], B[p:], B_lag)[0], 1e-6)
    np.testing.assert_allclose(grad, num_grad, rtol=1e-4, atol=1e-5)

    phi, _ = mod.pacf_reflect(np.tanh(par[4:4 + p]))
    assert np.max(np.abs(np.roots(np.r_[1.0, -phi]))) < 1.0

    demo = mod.three_point_reversal_demo()
    assert demo["shift_ages"][0] < demo["shift_ages"][1]
    assert demo["dilation_ages"][0] > demo["dilation_ages"][1]
    assert mod.godambe_efficiency_floor(1.0) == pytest.approx(1.0)
    assert mod.godambe_efficiency_floor(1.05) < 1.0


def test_multi_regime_cdf_align_and_power():
    mod = _load("multi_regime_validation")
    rng = np.random.default_rng(19)
    X = rng.normal(size=(120, 4))
    regimes = np.tile(np.arange(3), 40)
    stages = np.repeat(np.arange(3), 40)
    model = mod.fit_cdf_align(X, regimes, stages, n_stages=3)
    Y = mod.transform_cdf_align(model, X, regimes)
    assert np.all(np.isfinite(Y))
    assert mod.check_within_regime_ranks(X, Y, regimes)
    assert mod.min_engines_for_power(alpha=0.05, target_power=0.80, tol=-0.03) == 92


def test_linear_span_prefix_path_monotone():
    mod = _load("linear_span_fixed_stats")
    rng = np.random.default_rng(23)
    U, _ = np.linalg.qr(rng.normal(size=(30, 5)), mode="reduced")
    tau_lin, tau_lo, eig, H = mod.linear_span_prefix_path(U, q=0.35)
    assert np.all(np.diff(eig) >= -1e-12)
    assert np.all(np.diff(H) >= -1e-12)
    assert tau_lo <= tau_lin + 1e-12
