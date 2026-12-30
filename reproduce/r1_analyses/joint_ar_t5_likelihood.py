"""Unified conditional AR(p)--spline--Student-t5 likelihood and dilation scores.

Implements:
- PACF reflected-recursion mapping preserving AR(p) stationarity.
- Conditional Student-t5 negative log-likelihood and exact gradient (Eq. 16).
- Conditional Fisher information matrix with t5 factors 3/4 and 5/4 (Eq. 17).
- Scale-error envelope and Godambe efficiency factor (Proposition 6, Eqs. 18--19).
- Shift vs. remaining-life dilation score weighting (Eq. 3) and the three-point
  ranking-reversal counterexample (Section 5.3).

Usage:
    python joint_ar_t5_likelihood.py --demo
"""
import argparse
import math
import numpy as np
from scipy.optimize import minimize


def pacf_reflect(rho):
    """Map partial autocorrelations rho in (-1, 1)^p to stationary AR coefficients."""
    rho = np.asarray(rho, dtype=float)
    p = int(rho.size)
    phi = np.zeros(p, dtype=float)
    jac = np.zeros((p, p), dtype=float)
    for k in range(p):
        old = phi[:k].copy()
        new = old - rho[k] * old[::-1]
        if k > 0:
            jold = jac[:k, :].copy()
            jac[:k, :] = jold - rho[k] * jold[::-1, :].copy()
            jac[:k, k] = -old[::-1]
        phi[:k] = new
        phi[k] = rho[k]
        jac[k, :] = 0.0
        jac[k, k] = 1.0
    return phi, jac


def spline_hat_basis(x, n_knots=5):
    """Piecewise-linear hat basis across [0, 1] for log-scale modelling."""
    x = np.asarray(x, dtype=float)
    knots = np.linspace(0.0, 1.0, n_knots)
    step = knots[1] - knots[0]
    return np.maximum(0.0, 1.0 - np.abs(x[:, None] - knots[None, :]) / step)


def bernstein_cubic_basis(x):
    """Cubic Bernstein basis and derivative basis on [0, 1]."""
    x = np.asarray(x, dtype=float)
    q = 1.0 - x
    B = np.column_stack([q ** 3, 3.0 * x * q * q, 3.0 * x * x * q, x ** 3])
    dB = 3.0 * np.column_stack([-q * q, q * (1.0 - 3.0 * x), x * (2.0 - 3.0 * x), x * x])
    return B, dB


def conditional_t5_nll(par, y, Y_lag, H_scale, B, B_lag, nu=5.0):
    """Average conditional Student-t_nu NLL and analytic gradient (Eq. 16)."""
    y = np.asarray(y, dtype=float)
    Y_lag = np.asarray(Y_lag, dtype=float)
    H_scale = np.asarray(H_scale, dtype=float)
    B = np.asarray(B, dtype=float)
    B_lag = np.asarray(B_lag, dtype=float)
    par = np.asarray(par, dtype=float)

    n = y.size
    p = Y_lag.shape[1]
    beta = par[:4]
    raw = par[4:4 + p]
    gamma = par[4 + p:]

    rho = np.tanh(raw)
    phi, jphi = pacf_reflect(rho)

    V = Y_lag - (B_lag @ beta)
    u = y - (B @ beta) - V @ phi
    log_s = H_scale @ gamma
    s = np.exp(log_s)
    t = u / s

    half = (nu + 1.0) / 2.0
    logpdf = (
        math.lgamma(half) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi)
        - log_s - half * np.log1p((t * t) / nu)
    )
    nll = float(-np.mean(logpdf))

    gu = (nu + 1.0) * u / (nu * s * s + u * u) / n
    gh = (1.0 / n) - gu * u
    gphi = -(V.T @ gu)
    gb = -(B.T @ gu) + np.einsum("npj,n->pj", B_lag, gu).T @ phi
    grad = np.r_[gb, (1.0 - rho * rho) * (jphi.T @ gphi), H_scale.T @ gh]
    return nll, grad


def conditional_fisher_t5(grad_mu, grad_h, s):
    """Conditional Fisher information matrix for Student-t5 innovations (Eq. 17)."""
    grad_mu = np.asarray(grad_mu, dtype=float)
    grad_h = np.asarray(grad_h, dtype=float)
    s = np.asarray(s, dtype=float)
    w_loc = 3.0 / (4.0 * s ** 2)
    return (grad_mu.T * w_loc) @ grad_mu + 1.25 * (grad_h.T @ grad_h)


def godambe_efficiency_floor(c_s):
    """Lower bound kappa_G = 4 / (c_s^2 + c_s^{-2})^2 from Proposition 6(ii)."""
    if c_s < 1.0:
        raise ValueError("c_s must be >= 1")
    return 4.0 / (c_s ** 2 + c_s ** -2) ** 2


def dilation_scores(x, D_prime, T, alpha=0.0):
    """Remaining-life and starting-phase scores d_r, d_alpha (Eq. 3)."""
    x = np.asarray(x, dtype=float)
    D_prime = np.asarray(D_prime, dtype=float)
    d_r = -((1.0 - alpha) * x / T) * D_prime
    d_alpha = (1.0 - x) * D_prime
    return d_r, d_alpha


def fit_joint_ar_t5(series_list, p=1):
    """Fit pooled conditional AR(p)--spline--t5 model via L-BFGS-B."""
    flat = np.concatenate(series_list)
    mu = float(np.median(flat))
    sc = float(np.quantile(flat, 0.75) - np.quantile(flat, 0.25))
    if sc <= 0:
        raise ValueError("Zero IQR in input series")

    ys, Ys, Hs, Bs, Ls = [], [], [], [], []
    for raw_y in series_list:
        y = (np.asarray(raw_y, dtype=float) - mu) / sc
        n = len(y)
        if n <= p + 2:
            continue
        x = np.arange(1, n + 1, dtype=float) / n
        B, _ = bernstein_cubic_basis(x)
        H = spline_hat_basis(x, 5)
        ys.append(y[p:])
        Ys.append(np.stack([y[p - k:n - k] for k in range(1, p + 1)], axis=1))
        Hs.append(H[p:])
        Bs.append(B[p:])
        Ls.append(np.stack([B[p - k:n - k] for k in range(1, p + 1)], axis=1))
    y = np.concatenate(ys)
    Y = np.concatenate(Ys, axis=0)
    H = np.concatenate(Hs, axis=0)
    B = np.concatenate(Bs, axis=0)
    L = np.concatenate(Ls, axis=0)

    beta0 = np.linalg.lstsq(B, y, rcond=None)[0]
    resid = y - B @ beta0
    s0 = max(1e-6, float(np.median(np.abs(resid))) / 0.727)
    z0 = np.r_[beta0, np.full(p, 0.3), np.full(5, math.log(s0))]
    bounds = [(-np.inf, np.inf)] * 4 + [(-3.0, 3.0)] * p + [(-18.0, 18.0)] * 5
    res = minimize(
        conditional_t5_nll, z0, args=(y, Y, H, B, L),
        method="L-BFGS-B", jac=True, bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-11, "gtol": 1e-7},
    )
    phi, _ = pacf_reflect(np.tanh(res.x[4:4 + p]))
    roots = np.roots(np.r_[1.0, -phi]) if p > 0 else np.array([0.0])
    return {
        "beta": (res.x[:4] * sc + mu).tolist(),
        "phi": phi.tolist(),
        "gamma": (res.x[4 + p:] + math.log(sc)).tolist(),
        "max_root_modulus": float(np.max(np.abs(roots))),
        "nll": float(res.fun + math.log(sc)),
        "success": bool(res.success),
    }


def three_point_reversal_demo(q=0.35):
    """Exact Section 5.3 counterexample showing shift-to-dilation reversal."""
    x = np.array([0.1, 0.5, 0.9])
    inc_a = np.array([9.0, 0.0, 1.0])
    inc_b = np.array([0.0, 9.0, 1.0])

    def q_age(w):
        F = np.cumsum(w) / np.sum(w)
        return float(x[np.flatnonzero(F >= q)[0]])

    # Shift vs. fixed-zero-phase dilation
    shift_ages = (q_age(inc_a), q_age(inc_b))
    dil_ages = (q_age(inc_a * x ** 2), q_age(inc_b * x ** 2))

    # Free-phase projection at zero phase (in T^-2 units)
    def proj_total(inc):
        d_r = np.sqrt(inc) * x
        d_a = np.sqrt(inc) * (1.0 - x)
        return float(d_r @ d_r - (d_r @ d_a) ** 2 / (d_a @ d_a))

    return {
        "shift_ages": shift_ages,
        "dilation_ages": dil_ages,
        "free_phase_totals_T2": (proj_total(inc_a), proj_total(inc_b)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    demo = three_point_reversal_demo()
    print("Section 5.3 three-point counterexample (q=0.35):")
    print(f"  Shift ages (A, B):               {demo['shift_ages']} (A earlier)")
    print(f"  Fixed-phase dilation ages (A,B): {demo['dilation_ages']} (B earlier -- reversed)")
    print(f"  Free-phase totals (T^-2):        ({demo['free_phase_totals_T2'][0]:.3f}, {demo['free_phase_totals_T2'][1]:.3f})")
    print(f"  Godambe floor at c_s=1.05:       {godambe_efficiency_floor(1.05):.6f}")


if __name__ == "__main__":
    main()
