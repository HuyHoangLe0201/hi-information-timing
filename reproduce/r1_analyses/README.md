# R1 Standalone Analysis Scripts (`MSSP26-7347`)

These self-contained scripts accompany the revised manuscript
*A cumulative Fisher-information framework for the timing of health-indicator
information in prognostics* (Mechanical Systems and Signal Processing,
`MSSP26-7347`).

| Script | Manuscript target | Description | Seed(s) |
|---|---|---|---|
| `reference_projection_pivot.py` | Sec. 2.3 (Eq. 6), Sec. 4.3, Fig. 6, App. A (Lemma 2) | Exact reference-projected information and 4,000-trial cubic Monte Carlo coverage / rejection power for the Lemma 2 pivot vs. plug-in region | `20261212` |
| `common_level_budget.py` | Sec. 5.2, Fig. 8, Table 6, Part S7 | 2D timing vs. total budget and common profile-level crossings (`L/B = 0.05, 0.35, 0.50`; `0.5x-2x` scaling; `+inf` for unmet targets) | `20260924` |
| `joint_ar_t5_likelihood.py` | Sec. 2.1 (Eq. 3), Sec. 3.3 (Eqs. 16-19, Prop. 6), Sec. 5.3, Table 7, Parts S4-S5 | Stationary PACF `AR(p)`--5-knot-spline--Student-`t5` likelihood, conditional Fisher matrix, Godambe bound, dilation scores, and Section 5.3 three-point reversal demo | analytic / L-BFGS-B |
| `multi_regime_validation.py` | Sec. 5.4, Table 8, Part S8 | Stage-balanced per-regime CDF alignment, strict within-regime rank preservation check, invertible EMA recursion, and distribution-free engine power bound | `742` |
| `linear_span_fixed_stats.py` | Sec. 6 (Prop. 7), Fig. 9, Supp. Table S23 | Linear-span Rayleigh bound `tau_lin(0.35)`, leave-one-bearing-out transferred direction, and per-statistic fixed distributional comparisons | `20260924` |

## Quick demos (no external datasets required)

```bash
python reference_projection_pivot.py --trials 4000 --refs 4
python joint_ar_t5_likelihood.py --demo
python multi_regime_validation.py --demo
```

## Bearing-spectra scripts

After generating `spectra_pronostia.npz` and `spectra_xjtu.npz` with
`../prepare_spectra.py`:

```bash
python common_level_budget.py --pronostia ../spectra_pronostia.npz --xjtu ../spectra_xjtu.npz
python linear_span_fixed_stats.py --pronostia ../spectra_pronostia.npz
```
