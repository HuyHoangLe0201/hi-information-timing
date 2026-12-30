"""Reproduce the causal comparison of the paper (Table 9; Supplementary Table S20).

For every indicator and bearing, the information age is computed twice: with
the two-sided estimator used throughout the paper and with the strictly causal
one. The family gap is formed under each.

By default (`--floor-mode one_sided`), the causal noise floor passes each i.i.d.
resampled residual surrogate through the exact same trailing one-sided operator
used on the data. Pass `--floor-mode centred` to reproduce the legacy centred
surrogate floor comparison.

    python causal.py                        (matched one-sided floor, default)
    python causal.py --floor-mode centred   (legacy centred floor comparison)
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import hitiming as ht

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.environ.get("HITIMING_SPECTRA", HERE)
RIGS = {"PRONOSTIA": "spectra_pronostia.npz", "XJTU-SY": "spectra_xjtu.npz"}
Q = 0.35
SEED = 8675309          # a fresh generator with this seed for every record
PAPER_ONE_SIDED = {"PRONOSTIA": (0.641, 0.561), "XJTU-SY": (0.357, 0.029)}
PAPER_CENTRED_FLOOR = {"PRONOSTIA": (0.641, 0.563), "XJTU-SY": (0.357, 0.029)}


def one(job):
    rig, path, name, floor_mode, floor_reps, checkpoints = job
    z = np.load(path)
    f = z["centres"] / 1000.0
    func = ht.spectral.INDICATORS[name][1]
    centred, causal = [], []
    for u in sorted(k for k in z.files if k != "centres"):
        x = func(z[u].astype(float), f)
        x = x[np.isfinite(x)]
        if len(x) < 60:
            continue
        centred.append(ht.information_age(x, Q, floor_reps=floor_reps,
                                          rng=np.random.default_rng(SEED)))
        causal.append(ht.causal_information_age(
            x, Q, floor_reps=floor_reps, checkpoints=checkpoints,
            floor_mode=floor_mode, rng=np.random.default_rng(SEED)
        ))
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    return rig, name, med(centred), med(causal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor-mode", choices=("one_sided", "centred"), default="one_sided")
    ap.add_argument("--floor-reps", type=int, default=40)
    ap.add_argument("--checkpoints", type=int, default=40)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--pronostia", default=None)
    ap.add_argument("--xjtu", default=None)
    args = ap.parse_args()

    rig_files = {
        "PRONOSTIA": os.path.abspath(args.pronostia or os.path.join(FOLDER, RIGS["PRONOSTIA"])),
        "XJTU-SY": os.path.abspath(args.xjtu or os.path.join(FOLDER, RIGS["XJTU-SY"])),
    }
    jobs = [
        (rig, path, name, args.floor_mode, args.floor_reps, args.checkpoints)
        for rig, path in rig_files.items()
        if os.path.exists(path)
        for name in ht.spectral.INDICATORS
    ]
    if not jobs:
        print("no spectra found (run prepare_spectra.py first or pass --pronostia/--xjtu)")
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, jobs))
    fam = ht.spectral.families()
    print("floor_mode=%s floor_reps=%d checkpoints=%d" % (args.floor_mode, args.floor_reps, args.checkpoints))
    for rig in ("PRONOSTIA", "XJTU-SY"):
        r = {name: (c, u) for rg, name, c, u in rows if rg == rig}
        if not r:
            continue
        print("\n%s" % rig)
        print("%-22s %9s %9s" % ("indicator", "centred", "causal"))
        for name, (c, u) in r.items():
            print("%-22s %9.3f %9.3f" % (name, c, u))
        for k, label in ((0, "centred"), (1, "causal")):
            dm = float(np.median([r[n][k] for n in fam["distribution"]]))
            am = float(np.median([r[n][k] for n in fam["amount"]]))
            print("family %-8s dist=%.3f amt=%.3f gap=%.3f" % (label, dm, am, am - dm))


if __name__ == "__main__":
    main()
