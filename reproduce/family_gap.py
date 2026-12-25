"""Reproduce the applied bearing comparison of the paper (Table 5).

Ten indicators are computed from the 32-band vibration spectra of the
PRONOSTIA and XJTU-SY bearings; each indicator's information age tau_0.35 is
its median over the eligible bearings; the family gap is the median age of the
amount family minus that of the distributional family.

Default mode matches the revised manuscript (R1 / V18 Table 5): a single pass
using a fresh generator seeded 20260924 per (rig, indicator, bearing) record,
followed by 20,000 paired bootstrap draws with generator seed 710215 reset per
rig (matching the exact draw order of the consistency check).

Optional modes:
    --purged    also reproduce Table 5's "Gap, purged folds" row
                (oof="purged", purge=3, sequential seed 20260828)
    --r0        reproduce the original submission (R0) 3-stream / 4,000-draw
                audit (0.640 and 0.358)

Input: the band-power files written by prepare_spectra.py (spectra_pronostia.npz,
spectra_xjtu.npz) in this folder, or in the folder given by HITIMING_SPECTRA.

    python family_gap.py        (about six minutes)
"""
import argparse
import os

import numpy as np

import hitiming as ht

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.environ.get("HITIMING_SPECTRA", HERE)
RIGS = {"PRONOSTIA": "spectra_pronostia.npz", "XJTU-SY": "spectra_xjtu.npz"}
Q = 0.35
THRESHOLD = 0.90        # surviving fraction below which an age is flagged

# Revised manuscript (R1 / V18) Table 5 printed values
PAPER_V18 = {
    "PRONOSTIA": {
        "spectral entropy": 0.346, "spectral centroid": 0.531,
        "spectral spread": 0.151, "spectral Gini": 0.288,
        "top-8-band share": 0.359, "high/low band ratio": 0.312,
        "total power": 0.971, "peak band power": 0.972,
        "high-band power": 0.963, "log total power": 0.969,
        "gap": 0.641, "units": (0.216, 0.829), "both": (0.190, 0.839),
        "pos": 100.0, "purged_gap": 0.649,
    },
    "XJTU-SY": {
        "spectral entropy": 0.661, "spectral centroid": 0.509,
        "spectral spread": 0.463, "spectral Gini": 0.566,
        "top-8-band share": 0.491, "high/low band ratio": 0.602,
        "total power": 0.907, "peak band power": 0.900,
        "high-band power": 0.608, "log total power": 0.886,
        "gap": 0.355, "units": (0.055, 0.438), "both": (-0.101, 0.505),
        "pos": 93.6, "purged_gap": 0.388,
    },
}

# Original submission (R0) Table 5 printed values (for --r0 audit mode)
PAPER_R0 = {
    "PRONOSTIA": {
        "spectral entropy": 0.347, "spectral centroid": 0.531,
        "spectral spread": 0.151, "spectral Gini": 0.288,
        "top-8-band share": 0.360, "high/low band ratio": 0.312,
        "total power": 0.971, "peak band power": 0.972,
        "high-band power": 0.963, "log total power": 0.969,
        "gap": 0.640, "units": (0.215, 0.830), "both": (0.182, 0.841),
    },
    "XJTU-SY": {
        "spectral entropy": 0.661, "spectral centroid": 0.509,
        "spectral spread": 0.463, "spectral Gini": 0.561,
        "top-8-band share": 0.491, "high/low band ratio": 0.602,
        "total power": 0.907, "peak band power": 0.900,
        "high-band power": 0.614, "log total power": 0.886,
        "gap": 0.358, "units": (0.057, 0.439), "both": (-0.105, 0.501),
    },
}


def load_rig(path):
    z = np.load(path)
    f = z["centres"] / 1000.0
    units = sorted(k for k in z.files if k != "centres")
    per_unit = [ht.spectral.spectral_indicators(z[u].astype(float), f) for u in units]
    return per_unit, units


def vectorized_bootstrap_v18(age_matrix, is_dist, n_boot=20000, seed=710215):
    """Exact vectorized paired bootstrap used in V18 Table 5.

    Parameters
    ----------
    age_matrix : ndarray of shape (n_indicators, n_eligible_units)
        Rows ordered alphabetically by indicator label (matching groupby).
    is_dist : bool ndarray of shape (n_indicators,)
        True for distributional indicators, False for amount indicators.
    """
    rng = np.random.default_rng(seed)
    n_units = age_matrix.shape[1]
    idx = rng.integers(0, n_units, (n_boot, n_units))
    dev = np.median(age_matrix[:, idx], axis=2)
    pair = np.median(dev[~is_dist], axis=0) - np.median(dev[is_dist], axis=0)

    def _extra(X):
        return X[rng.integers(0, len(X), X.shape), np.arange(X.shape[1])]

    d_part = _extra(dev[is_dist])
    a_part = _extra(dev[~is_dist])
    both = np.median(a_part, axis=0) - np.median(d_part, axis=0)
    return {
        "units": tuple(float(v) for v in np.quantile(pair, [0.025, 0.975])),
        "both": tuple(float(v) for v in np.quantile(both, [0.025, 0.975])),
        "share_positive": float(np.mean(both > 0)),
    }


def run_v18(do_purged=False):
    fam = ht.spectral.families()
    labels = sorted(ht.spectral.INDICATORS)
    is_dist = np.array([ht.spectral.INDICATORS[name][0] == "distribution"
                        for name in labels])
    for rig, fn in RIGS.items():
        path = os.path.join(FOLDER, fn)
        if not os.path.exists(path):
            print("%s: %s not found (run prepare_spectra.py first)" % (rig, fn))
            continue
        per_unit, units = load_rig(path)
        table = {}
        for name in ht.spectral.INDICATORS:
            ages, surv = [], []
            for ind in per_unit:
                p = ht.information_profile(ind[name], rng=np.random.default_rng(20260924))
                if p is None:
                    ages.append(np.nan)
                    surv.append(np.nan)
                else:
                    ages.append(p.age(Q))
                    surv.append(p.surviving_fraction(Q))
            ages_arr = np.asarray(ages, float)
            surv_arr = np.asarray(surv, float)
            ok = np.isfinite(ages_arr)
            table[name] = {
                "age": ages_arr,
                "median_age": float(np.median(ages_arr[ok])),
                "median_surviving_fraction": float(np.median(surv_arr[ok])),
            }
        print("\n%s, %d bearings (V18 / R1 single-pass per-record seed 20260924)"
              % (rig, len(units)))
        print("%-22s %-13s %8s %8s %10s" % ("indicator", "family", "age", "paper",
                                            "surviving"))
        for name, r in table.items():
            print("%-22s %-13s %8.3f %8.3f %10.3f" % (
                name, ht.spectral.INDICATORS[name][0], r["median_age"],
                PAPER_V18[rig][name], r["median_surviving_fraction"]))
        reliable = [n for n, r in table.items()
                    if r["median_surviving_fraction"] >= THRESHOLD]
        med = lambda names: float(np.median([table[n]["median_age"] for n in names
                                             if n in reliable]))
        gap = med(fam["amount"]) - med(fam["distribution"])
        print("family gap %.3f (paper %.3f)" % (gap, PAPER_V18[rig]["gap"]))

        keep = np.any([np.isfinite(table[name]["age"]) for name in labels], axis=0)
        mat = np.array([table[name]["age"][keep] for name in labels], float)
        boot = vectorized_bootstrap_v18(mat, is_dist, n_boot=20000, seed=710215)
        print("  95%% interval, bearings resampled:              [%+.3f, %+.3f]"
              "   paper [%+.3f, %+.3f]" % (boot["units"] + PAPER_V18[rig]["units"]))
        print("  95%% interval, bearings and indicators resampled: [%+.3f, %+.3f]"
              "   paper [%+.3f, %+.3f]; %.1f%% positive (paper %.1f%%)"
              % (boot["both"] + PAPER_V18[rig]["both"]
                 + (100.0 * boot["share_positive"], PAPER_V18[rig]["pos"])))

        if do_purged:
            rng_p = np.random.default_rng(20260828)
            records = {name: [ind[name] for ind in per_unit]
                       for name in ht.spectral.INDICATORS}
            ptable = ht.indicator_ages(records, q=Q, oof="purged", purge=3, rng=rng_p)
            prel = [n for n, r in ptable.items()
                    if r["median_surviving_fraction"] >= THRESHOLD]
            pgap = (float(np.median([ptable[n]["median_age"] for n in fam["amount"]
                                     if n in prel]))
                    - float(np.median([ptable[n]["median_age"] for n in fam["distribution"]
                                       if n in prel])))
            print("  purged-folds gap (oof='purged', purge=3):        %.3f"
                  "   paper %.3f" % (pgap, PAPER_V18[rig]["purged_gap"]))


def run_r0():
    fam = ht.spectral.families()
    rng_table = np.random.default_rng(8675309)      # R0 Table 5: indicators, then bearings
    rng_units = np.random.default_rng(20260828)     # R0 intervals: bearings, then indicators
    rng_boot = np.random.default_rng(20260924)      # R0 bootstrap: one generator, both rigs
    for rig, fn in RIGS.items():
        path = os.path.join(FOLDER, fn)
        if not os.path.exists(path):
            print("%s: %s not found (run prepare_spectra.py first)" % (rig, fn))
            continue
        per_unit, units = load_rig(path)
        records = {name: [ind[name] for ind in per_unit] for name in ht.spectral.INDICATORS}
        table = ht.indicator_ages(records, q=Q, rng=rng_table)
        print("\n%s, %d bearings (R0 legacy 3-stream audit)" % (rig, len(units)))
        print("%-22s %-13s %8s %8s %10s" % ("indicator", "family", "age", "paper",
                                            "surviving"))
        for name, r in table.items():
            print("%-22s %-13s %8.3f %8.3f %10.3f" % (
                name, ht.spectral.INDICATORS[name][0], r["median_age"],
                PAPER_R0[rig][name], r["median_surviving_fraction"]))
        reliable = [n for n, r in table.items()
                    if r["median_surviving_fraction"] >= THRESHOLD]
        med = lambda names: float(np.median([table[n]["median_age"] for n in names
                                             if n in reliable]))
        gap = med(fam["amount"]) - med(fam["distribution"])
        print("family gap %.3f (paper %.3f)" % (gap, PAPER_R0[rig]["gap"]))

        ages = {name: [] for name in ht.spectral.INDICATORS}
        for ind in per_unit:
            for name in ht.spectral.INDICATORS:
                ages[name].append(ht.information_age(ind[name], Q, rng=rng_units))
        boot = ht.bootstrap_family_gap(ages, fam["distribution"], fam["amount"],
                                       n_boot=4000, seed=rng_boot)
        print("  95%% interval, bearings resampled:              [%+.3f, %+.3f]"
              "   paper [%+.3f, %+.3f]" % (boot["units"] + PAPER_R0[rig]["units"]))
        print("  95%% interval, bearings and indicators resampled: [%+.3f, %+.3f]"
              "   paper [%+.3f, %+.3f]; %.1f%% positive"
              % (boot["units_and_indicators"] + PAPER_R0[rig]["both"]
                 + (100.0 * boot["share_positive"],)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--r0", action="store_true",
                        help="Run legacy R0 3-stream / 4,000-draw Table 5 audit")
    parser.add_argument("--purged", action="store_true",
                        help="Also compute V18 Table 5 purged-folds row")
    args = parser.parse_args()
    if args.r0:
        run_r0()
    else:
        run_v18(do_purged=args.purged)


if __name__ == "__main__":
    main()
