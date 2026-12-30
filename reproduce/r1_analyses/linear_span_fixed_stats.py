"""Linear-span Rayleigh bound and fixed distributional comparators (Sec. 6, Table S23).

Computes Proposition 7's earliest linear-combination age tau_lin(q), the
leave-one-bearing-out transferred total-maximising direction, and each of the
six fixed distributional statistics individually without retrospective selection.

Usage:
    python linear_span_fixed_stats.py --pronostia spectra_pronostia.npz
"""
import argparse
import os
import numpy as np
from scipy.linalg import eigh
from scipy.signal import savgol_filter

import hitiming as ht
from hitiming._core import oof_trend_interleaved, robust_scale, window_length


def linear_span_prefix_path(U, q=0.35):
    """Cumulative hat-matrix leverage H and leading generalised eigenvalue lambda_max."""
    H = (U ** 2).sum(axis=1).cumsum()
    B = np.zeros((U.shape[1], U.shape[1]))
    eig_max = []
    first_cross = None
    for k, row in enumerate(U):
        B += np.outer(row, row)
        vals = np.linalg.eigvalsh(B)
        eig_max.append(float(vals[-1]))
        if first_cross is None and vals[-1] >= q:
            first_cross = k + 1
    tau_lin = (first_cross / len(U)) if first_cross is not None else float("nan")
    tau_H_lo = float((1 + np.searchsorted(H, q)) / len(U))
    return tau_lin, tau_H_lo, np.asarray(eig_max), H


def evaluate_pronostia_linear_span(npz_path, q=0.35, seed=20260924):
    z = np.load(npz_path)
    f = z["centres"] / 1000.0
    units = sorted(k for k in z.files if k != "centres")
    fam = ht.spectral.families()
    dist_names = fam["distribution"]

    Z_by_unit = {}
    dir_by_unit = {}
    tau_lin_list = []
    dist_ages = {k: [] for k in dist_names}

    for u in units:
        X = z[u].astype(float)
        n = len(X)
        w = window_length(n, 0.08)
        F = savgol_filter(X, w, 2, deriv=1, delta=1.0 / n, axis=0)
        U, s, _ = np.linalg.svd(F, full_matrices=False)
        rank = int(np.sum(s > s[0] * 1e-9))
        tau_lin, _, _, _ = linear_span_prefix_path(U[:, :rank], q=q)
        tau_lin_list.append(tau_lin)

        # Standardised features & leave-one-unit-out leading total-information eigenvector
        sc = np.array([robust_scale(col) for col in X.T])
        Z = (X - np.median(X, axis=0)) / np.where(sc > 0, sc, 1.0)
        R = np.stack([col - oof_trend_interleaved(col, w // 2) for col in Z.T], axis=1)
        rs = np.array([robust_scale(col) for col in R.T])
        C = np.corrcoef(R, rowvar=False) * (1.0 - 1e-6) + np.eye(X.shape[1]) * 1e-6
        S = C * np.outer(rs, rs)
        D = savgol_filter(Z, w, 2, deriv=1, delta=1.0 / n, axis=0)
        _, vecs = eigh(D.T @ D, S)
        a = vecs[:, -1]
        a = a / np.linalg.norm(a) * np.sign(float(np.sum(D @ a)))
        Z_by_unit[u] = Z
        dir_by_unit[u] = a

        inds = ht.spectral.spectral_indicators(X, f)
        for name in dist_names:
            p = ht.information_profile(inds[name], rng=np.random.default_rng(seed))
            dist_ages[name].append(p.age(q) if p is not None else float("nan"))

    pooled_ages = []
    for u in units:
        src = np.mean([v for t, v in dir_by_unit.items() if t != u], axis=0)
        src = src / np.linalg.norm(src)
        p = ht.information_profile(Z_by_unit[u] @ src, rng=np.random.default_rng(seed))
        pooled_ages.append(p.age(q) if p is not None else float("nan"))
    pooled_arr = np.asarray(pooled_ages, dtype=float)

    rows = []
    for name in dist_names:
        arr = np.asarray(dist_ages[name], dtype=float)
        wins = int(np.sum(arr < pooled_arr))
        margin = float(np.nanmedian(pooled_arr - arr))
        rows.append((name, float(np.nanmedian(arr)), wins, len(units), margin))
    return float(np.median(tau_lin_list)), float(np.nanmedian(pooled_arr)), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pronostia", default="spectra_pronostia.npz")
    args = ap.parse_args()
    if not os.path.exists(args.pronostia):
        print(f"{args.pronostia} not found (run prepare_spectra.py first)")
        return
    tau_lin, pooled_med, rows = evaluate_pronostia_linear_span(args.pronostia)
    print(f"Median tau_lin(0.35): {tau_lin:.4f}")
    print(f"Median transferred linear age (pooled): {pooled_med:.3f}")
    print(f"{'Fixed statistic':22s} {'med age':>8s} {'wins':>8s} {'med margin':>11s}")
    for name, med, w, tot, mar in rows:
        print(f"{name:22s} {med:8.3f} {w:4d}/{tot:<3d} {mar:11.3f}")


if __name__ == "__main__":
    main()
