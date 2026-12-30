"""Two-dimensional timing vs. total budget and common profile-level crossings.

Reproduces the shared profile-level crossings (Table 6; Figure 8; Section 5.2)
with unattained thresholds mapped explicitly to +inf prior to nested medians.

Usage:
    python common_level_budget.py --pronostia spectra_pronostia.npz --xjtu spectra_xjtu.npz
"""
import argparse
import os
import numpy as np

import hitiming as ht


def crossing_age(curve, tau, level):
    """First normalised age at which cumulative profile attains `level` (or +inf)."""
    curve = np.asarray(curve, dtype=float)
    tau = np.asarray(tau, dtype=float)
    idx = np.flatnonzero(curve >= level)
    return float(tau[idx[0]]) if len(idx) else float("inf")


def nested_median_crossing(records_by_ind, indicator_names, level):
    """Nested median age (per indicator median across units, then across indicators).

    Unattained thresholds enter as +inf so unmet demands remain distinct from
    crossings at failure.
    """
    per_ind_ages = []
    reached = 0
    total = 0
    for name in indicator_names:
        ages = []
        for prof in records_by_ind[name]:
            # Unnormalised cumulative corrected density curve
            G = np.cumsum(prof.corrected)
            a = crossing_age(G, prof.tau, level)
            ages.append(a)
            total += 1
            if np.isfinite(a):
                reached += 1
        per_ind_ages.append(float(np.median(ages)))
    return reached, total, float(np.median(per_ind_ages))


def evaluate_common_levels(profiles_by_ind, ratios=(0.05, 0.35, 0.50), multipliers=(0.5, 1.0, 2.0)):
    """Compute reference budget B, crossing counts, and nested medians across L/B."""
    fam = ht.spectral.families()
    all_names = fam["distribution"] + fam["amount"]
    budgets = {k: float(np.median([p.budget for p in profiles_by_ind[k]])) for k in all_names}
    B = float(np.median(list(budgets.values())))

    dist_med = float(np.median([budgets[k] for k in fam["distribution"]]))
    amt_med = float(np.median([budgets[k] for k in fam["amount"]]))
    rows = []
    for r in ratios:
        L = r * B
        for m in multipliers:
            if r != 0.35 and m != 1.0:
                continue
            dr, dt, dm = nested_median_crossing(profiles_by_ind, fam["distribution"], L / m)
            ar, at, am = nested_median_crossing(profiles_by_ind, fam["amount"], L / m)
            rows.append({
                "ratio": r,
                "mult": m,
                "dist_reached": f"{dr}/{dt}",
                "dist_median": dm,
                "amt_reached": f"{ar}/{at}",
                "amt_median": am,
            })
    return {"B": B, "amt_over_dist_budget": amt_med / dist_med, "rows": rows}


def load_profiles(npz_path, seed=20260924):
    z = np.load(npz_path)
    f = z["centres"] / 1000.0
    units = sorted(k for k in z.files if k != "centres")
    out = {k: [] for k in ht.spectral.INDICATORS}
    for name, (_, fn) in ht.spectral.INDICATORS.items():
        for u in units:
            x = fn(z[u].astype(float), f)
            x = x[np.isfinite(x)]
            if len(x) < 60:
                continue
            p = ht.information_profile(x, rng=np.random.default_rng(seed))
            if p is not None:
                out[name].append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pronostia", default="spectra_pronostia.npz")
    ap.add_argument("--xjtu", default="spectra_xjtu.npz")
    ap.add_argument("--seed", type=int, default=20260924)
    args = ap.parse_args()

    for label, path in (("PRONOSTIA", args.pronostia), ("XJTU-SY", args.xjtu)):
        if not os.path.exists(path):
            print(f"{label}: {path} not found (skipping; run prepare_spectra.py first)")
            continue
        profs = load_profiles(path, seed=args.seed)
        res = evaluate_common_levels(profs)
        print(f"\n{label}: B={res['B']:.3e}, amount/dist budget ratio={res['amt_over_dist_budget']:.2f}x")
        print(f"{'L/B':>6s} {'mult':>5s} {'dist':>16s} {'amount':>16s}")
        for row in res["rows"]:
            dm = "+inf" if not np.isfinite(row["dist_median"]) else f"{row['dist_median']:.3f}"
            am = "+inf" if not np.isfinite(row["amt_median"]) else f"{row['amt_median']:.3f}"
            print(f"{row['ratio']:6.2f} {row['mult']:5.1f} {row['dist_reached'] + ', ' + dm:>16s} {row['amt_reached'] + ', ' + am:>16s}")


if __name__ == "__main__":
    main()
