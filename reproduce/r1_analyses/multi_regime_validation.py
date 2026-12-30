"""Multi-regime CDF alignment, lag-leakage check, and power bound (Table 8, Sec. 5.4).

Implements the stage-balanced per-regime monotone rank alignment used on
simulated C-MAPSS FD004/FD002/FD001 fleets, the invertible exponential moving
average recursion X_t = (Z_t - (1-a) Z_{t-1}) / a explaining lag-one leakage,
and the distribution-free within-engine power bound (92 engines for 80% power
at alpha=0.05 and tolerance -0.03).

Usage:
    python multi_regime_validation.py --demo
"""
import argparse
import math
import numpy as np
from scipy.stats import rankdata


def fit_cdf_align(train, regimes, stages, n_stages=3):
    """Fit per-regime, stage-balanced monotone rank maps to a common [0, 1] scale."""
    x = np.asarray(train, dtype=float)
    regimes = np.asarray(regimes).ravel()
    stages = np.asarray(stages).ravel()
    if not (x.ndim == 2 and len(regimes) == len(stages) == len(x)):
        raise ValueError("Incompatible input shapes")

    model = []
    unique_regimes = sorted(np.unique(regimes))
    for d in range(x.shape[1]):
        rd = {}
        for g in unique_regimes:
            mg = regimes == g
            support, weights = [], []
            for s in range(n_stages):
                ms = mg & (stages == s)
                if not np.any(ms):
                    continue
                u, c = np.unique(x[ms, d], return_counts=True)
                support.append(u)
                weights.append(c / float(c.sum()) / float(n_stages))
            if not support:
                continue
            allv = np.concatenate(support)
            allw = np.concatenate(weights)
            u, inv = np.unique(allv, return_inverse=True)
            w = np.bincount(inv, weights=allw)
            w = w / w.sum()
            mid = np.cumsum(w) - 0.5 * w
            rd[int(g)] = (u, mid)
        model.append(rd)
    return model


def _monotone_interp_linear_tails(x, u, r):
    if len(u) == 1:
        return r[0] + (x - u[0])
    dx = u[-1] - u[0]
    slope = max(abs((r[-1] - r[0]) / dx) if dx > 0 else 1.0, 1e-12)
    y = np.interp(x, u, r)
    y = np.where(x < u[0], r[0] + slope * (x - u[0]), y)
    y = np.where(x > u[-1], r[-1] + slope * (x - u[-1]), y)
    return y


def transform_cdf_align(model, data, regimes):
    """Apply fitted per-regime rank maps with strictly increasing linear tails."""
    x = np.asarray(data, dtype=float)
    regimes = np.asarray(regimes).ravel()
    out = np.full_like(x, np.nan)
    for d in range(x.shape[1]):
        for g, (u, r) in model[d].items():
            m = regimes == g
            if np.any(m):
                out[m, d] = _monotone_interp_linear_tails(x[m, d], u, r)
    return out


def check_within_regime_ranks(raw, aligned, regimes):
    """Verify strict rank preservation within every operating regime."""
    raw = np.asarray(raw, dtype=float)
    aligned = np.asarray(aligned, dtype=float)
    regimes = np.asarray(regimes).ravel()
    for g in np.unique(regimes):
        m = regimes == g
        for d in range(raw.shape[1]):
            if not np.array_equal(rankdata(raw[m, d]), rankdata(aligned[m, d])):
                return False
    return True


def ema_smooth(X, alpha=0.2):
    """Causal exponential moving average Z_t = (1-alpha) Z_{t-1} + alpha X_t."""
    X = np.asarray(X, dtype=float)
    Z = X.copy()
    for t in range(1, len(X)):
        Z[t] = (1.0 - alpha) * Z[t - 1] + alpha * X[t]
    return Z


def min_engines_for_power(alpha=0.05, target_power=0.80, tol=-0.03):
    """Distribution-free upper-bound engine count for DeltaAUC >= tol (Supp. Part S8)."""
    lam = (1.0 + tol)  # mass at -1 vs. zero mean null -> lambda = (1 + tol) / (1 + 0)
    # Using exact Supplement S8 formula: lambda = (1 + tol) / (1 + mu) at mu = 0
    return int(math.ceil(math.log(alpha / target_power) / math.log(lam)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    n_req = min_engines_for_power(alpha=0.05, target_power=0.80, tol=-0.03)
    print(f"Minimum engines for 80% power at alpha=0.05, tol=-0.03: {n_req}")
    rng = np.random.default_rng(742)
    X = rng.normal(size=(50, 2))
    Z = ema_smooth(X, alpha=0.2)
    X_rec = 5.0 * Z[1:] - 4.0 * Z[:-1]
    print(f"EMA invertibility max error |X_t - (5 Z_t - 4 Z_{{t-1}})|: {np.max(np.abs(X[1:] - X_rec)):.2e}")


if __name__ == "__main__":
    main()
