"""Reference-projected Fisher information and exact quadratic pivot (Eq. 6, Lemma 2).

Reproduces the cubic reference-trend Monte Carlo coverage and rejection-power
benchmark reported in Section 4.3, Figure 6, and Appendix A (MSSP26-7347).

Usage:
    python reference_projection_pivot.py --trials 4000 --refs 4 --seed 20261212
"""
import argparse
import numpy as np
from scipy.stats import chi2


def projected_information(d, X, P):
    """Exact reference-projected information J_m = min_v {||d - X v||^2 + v^T P v}."""
    d = np.asarray(d, dtype=float)
    X = np.asarray(X, dtype=float)
    P = np.asarray(P, dtype=float)
    gram = X.T @ X + P
    rhs = X.T @ d
    # Moore-Penrose pseudoinverse handles rank-deficient / private-nuisance blocks
    return float(d @ d - rhs @ np.linalg.pinv(gram) @ rhs)


def _design_cubic(x):
    """Cubic trend basis [1, x, x^2, x^3]."""
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.ones_like(x), x, x ** 2, x ** 3])


def _shifted_basis(x, d):
    """Shifted basis at raw times x + d."""
    return _design_cubic(np.asarray(x, dtype=float) + d)


def _pivot_stat(y_target, x_target, beta_hat, P_ref, shift, sigma=1.0):
    """Exact two-coordinate quadratic pivot statistic of Lemma 2.

    Projects residuals orthogonal to unit-specific constant offset (Q^T) and
    accounts for covariance V_d = sigma^2 * Q^T (I + A_d P_ref^{-1} A_d^T) Q
    of the residual r_d = Q^T (y_target - B_d beta_hat).
    """
    n = len(y_target)
    ones = np.ones((n, 1))
    Q, _ = np.linalg.qr(ones, mode="complete")
    Q = Q[:, 1:]  # (n, n-1) orthonormal complement to constant offset

    B_d = _shifted_basis(x_target, shift)
    A_d = Q.T @ B_d
    r_d = Q.T @ y_target - A_d @ beta_hat

    P_inv = np.linalg.inv(P_ref)
    V_d = (sigma ** 2) * (np.eye(n - 1) + A_d @ P_inv @ A_d.T)
    eigvals, eigvecs = np.linalg.eigh(V_d)
    eigvals = np.clip(eigvals, 1e-12, None)
    W_d = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T

    # Two-coordinate subspace spanned by [x, x^2] (orthogonal to constant)
    L_sub = Q.T @ np.column_stack([x_target, x_target ** 2])
    U_d, _ = np.linalg.qr(W_d @ L_sub, mode="reduced")
    z = U_d.T @ (W_d @ r_d)
    return float(z @ z)


def _plugin_stat(y_target, x_target, beta_hat, shift, sigma=1.0):
    """Naive plug-in statistic treating beta_hat as exact (P = infinity)."""
    n = len(y_target)
    ones = np.ones((n, 1))
    Q, _ = np.linalg.qr(ones, mode="complete")
    Q = Q[:, 1:]
    B_d = _shifted_basis(x_target, shift)
    r_d = Q.T @ (y_target - B_d @ beta_hat)
    L_sub = Q.T @ np.column_stack([x_target, x_target ** 2])
    U_d, _ = np.linalg.qr(L_sub, mode="reduced")
    z = U_d.T @ (r_d / sigma)
    return float(z @ z)


def run_cubic_pivot_mc(n_trials=4000, n_refs=4, n_obs=40, sigma=0.05,
                       true_shift=0.0, alt_shift=0.20, alpha=0.05, seed=20261212):
    """Monte Carlo verification of exact Lemma 2 pivot vs. plug-in normal region."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n_obs)
    beta_true = np.array([0.0, 0.2, -0.5, 1.8])
    B_ref = _design_cubic(x)
    X_ref = np.vstack([B_ref] * n_refs)
    P_ref = X_ref.T @ X_ref
    P_ref_inv = np.linalg.inv(P_ref)

    # Known-trend and projected shift information at shift = 0
    d_score = (beta_true[1] + 2.0 * beta_true[2] * x + 3.0 * beta_true[3] * x ** 2) / sigma
    ones = np.ones((n_obs, 1))
    Q, _ = np.linalg.qr(ones, mode="complete")
    Q = Q[:, 1:]
    X_nuis = np.hstack([ones / sigma, B_ref / sigma])
    P_pad = np.zeros((5, 5))
    P_pad[1:, 1:] = P_ref / (sigma ** 2)
    j_known = projected_information(d_score, ones / sigma, np.zeros((1, 1)))
    j_proj = projected_information(d_score, X_nuis, P_pad)

    crit = float(chi2.ppf(1.0 - alpha, df=2))
    cov_exact = 0
    cov_plugin = 0
    rej_exact = 0
    rej_plugin = 0

    mu_ref = B_ref @ beta_true
    mu_tar = _shifted_basis(x, true_shift) @ beta_true
    for _ in range(n_trials):
        y_ref = np.tile(mu_ref, n_refs) + sigma * rng.standard_normal(n_obs * n_refs)
        beta_hat = P_ref_inv @ (X_ref.T @ y_ref)
        y_tar = mu_tar + sigma * rng.standard_normal(n_obs)

        stat0_ex = _pivot_stat(y_tar, x, beta_hat, P_ref, true_shift, sigma)
        stat0_pl = _plugin_stat(y_tar, x, beta_hat, true_shift, sigma)
        stata_ex = _pivot_stat(y_tar, x, beta_hat, P_ref, alt_shift, sigma)
        stata_pl = _plugin_stat(y_tar, x, beta_hat, alt_shift, sigma)

        cov_exact += int(stat0_ex <= crit)
        cov_plugin += int(stat0_pl <= crit)
        rej_exact += int(stata_ex > crit)
        rej_plugin += int(stata_pl > crit)

    return {
        "n_trials": n_trials,
        "n_refs": n_refs,
        "j_known_offset_removed": j_known,
        "j_projected": j_proj,
        "coverage_exact": cov_exact / n_trials,
        "coverage_plugin": cov_plugin / n_trials,
        "power_alt_exact": rej_exact / n_trials,
        "power_alt_plugin": rej_plugin / n_trials,
        "nominal": 1.0 - alpha,
        "theoretical_plugin_ref": 1.0 - (alpha ** (n_refs / (n_refs + 1.0))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=4000)
    ap.add_argument("--refs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    res = run_cubic_pivot_mc(n_trials=args.trials, n_refs=args.refs, seed=args.seed)
    print(f"Cubic reference projection & Lemma 2 pivot (K={res['n_refs']}, {res['n_trials']} trials)")
    print(f"  J (known ref, private offset): {res['j_known_offset_removed']:.2f}")
    print(f"  J (fitted ref, projected):     {res['j_projected']:.2f}")
    print(f"  95% coverage (exact pivot):    {100*res['coverage_exact']:.2f}% (nominal {100*res['nominal']:.1f}%)")
    print(f"  95% coverage (naive plug-in):  {100*res['coverage_plugin']:.2f}% (approx {100*res['theoretical_plugin_ref']:.2f}%)")
    print(f"  Power at +0.20 shift (exact):  {100*res['power_alt_exact']:.2f}%")
    print(f"  Power at +0.20 shift (plugin): {100*res['power_alt_plugin']:.2f}%")


if __name__ == "__main__":
    main()
