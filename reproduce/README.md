# Reproducing the applied result of the paper

These scripts reproduce the revised manuscript's (R1) comparison of
distributional and amplitude vibration indicators with the `hitiming` package.

## 1. Get the datasets

* **PRONOSTIA** (FEMTO-ST, IEEE PHM 2012 Prognostic Challenge): the folder
  containing `Learning_set/` and `Full_Test_Set/`.
* **XJTU-SY** bearing datasets (Wang et al., IEEE Trans. Reliability, 2020):
  the folder containing `35Hz12kN/`, `37.5Hz11kN/` and `40Hz10kN/`.

## 2. Build the spectra

```bash
pip install pandas
python prepare_spectra.py pronostia /path/to/PRONOSTIA     # -> spectra_pronostia.npz
python prepare_spectra.py xjtu /path/to/XJTU-SY_Bearing_Datasets   # -> spectra_xjtu.npz
```

Each acquisition of the horizontal accelerometer becomes 32 band powers of
400 Hz. Expected array dimensions:

* `spectra_pronostia.npz`: 16 bearings, 23,461 rows (`Bearing1_4` uses a
  different file separator and is skipped).
* `spectra_xjtu.npz`: 15 bearings, 9,216 rows (13 meet the `n >= 60` length
  screen).

## 3. Run

| script | reproduces | runtime |
|---|---|---|
| `family_gap.py` | Table 5: single-pass V18 per-record ages (seed `20260924`), family gaps (`0.641` and `0.355`), and 20,000-draw paired bootstrap intervals (seed `710215`, reset per rig) | ~6 min |
| `family_gap.py --purged` | Also reproduces Table 5's `Gap, purged folds` row (`0.649` and `0.388`; `oof="purged", purge=3`, sequential seed `20260828`) | +~6 min |
| `family_gap.py --r0` | Original submission (R0) 3-stream / 4,000-draw audit (`0.640` and `0.358`) | ~10 min |
| `causal.py` | Table 9 (and Supplementary Table S20): family gap under the two-sided and strictly causal estimators with matched one-sided surrogate floor (default `--floor-mode one_sided`; pass `--floor-mode centred` for the legacy centred floor check) | ~30 min on 10 cores |
| `r1_analyses/` | Standalone R1 analysis scripts (Fig. 6 pivot, Table 6 / Fig. 8 common levels, Table 7 / Sec. 3.3 joint AR(p)--spline--t5 & dilation, Table 8 multi-regime alignment, Sec. 6 / Table S23 linear span) | seconds to minutes |

The scripts print the published values beside the recomputed ones using the
exact seeds of the paper's analysis. See `r1_manifest.md` for the full
Table/Figure/Proposition-to-script reproducibility map.

Set `HITIMING_SPECTRA=/path/to/folder` if the `.npz` files are elsewhere.
