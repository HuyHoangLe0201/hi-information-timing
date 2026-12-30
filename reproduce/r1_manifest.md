# Reproducibility Manifest (MSSP Revised Manuscript R1 / V18)

This manifest maps every table, figure, theoretical statement, and
supplementary part in the revised manuscript to its public dataset source,
code location, random seed, and execution status.

## Recorded Software Environment

| Component | Version |
|---|---|
| Python | 3.12.6 |
| NumPy | 2.2.4 |
| SciPy | 1.15.2 |
| pandas | 2.3.3 |
| pytest | 9.1.1 |

No public dataset is redistributed in this repository; obtain raw records from
the original providers listed in `README.md` and the manuscript Data
availability section.

## Public Dataset Inventory (Table 2)

| Dataset | Type | Records | Role in R1 |
|---|---|---|---|
| PRONOSTIA (IEEE PHM 2012) | Experimental bearing | 17 scalar / 16 spectra (`Bearing1_4` skipped) | Dispersion benchmark, duration tests, Tables 3--7, 9 |
| XJTU-SY | Experimental bearing | 15 total (13 with `n >= 60`) | Spectra, duration tests, Tables 5--7, 9 |
| NASA PCoE Li-ion batteries | Experimental cell | 4 (`n = 61`--`125`, median `89`) | Short-record caveat, Tables 3--4, Secs. 4.2, 5.1, 5.4 |
| C-MAPSS FD001 | Simulated turbofan | 100 complete | Dispersion benchmark, Tables 3--4 |
| C-MAPSS FD004 | Simulated turbofan | 249 complete + 248 official cut | Multi-regime validation, Tables 3, 8 |
| C-MAPSS FD002 | Simulated turbofan | 260 complete + 259 official cut | Cross-fleet regime transfer, Table 8 |

Primary comparison total: **385** records (36 experimental + 349 simulated FD001/FD004), plus 260 complete FD002 records and 507 cut test engines.

## Code Map: Main Tables & Figures

| Manuscript Item | Description | Script / Archive |
|---|---|---|
| Table 1, Figs. 1 & 4 | Notation, logical structure, two-branch workflow | Conceptual / TikZ diagrams |
| Tables 2--3, Fig. 5 | Datasets, dispersion benchmark, decimated turbofan slopes (censoring in Supp. Table S14, Fig. S9) | `paper-analysis` branch (R0) + R1 archive (acceptance release) |
| Fig. 6 | Clock identifiability, reference-trend coverage & calibration | `reproduce/r1_analyses/reference_projection_pivot.py` |
| Table 4 | Relative information age across 15 indicators | `paper-analysis` branch (`hitiming.information_age`) |
| Table 5 | Ten spectral indicators, gaps (`0.641`, `0.355`), 20,000-draw CIs, purged folds (`0.649`, `0.388`) | `reproduce/family_gap.py` (default V18; `--purged`; `--r0`) |
| Table 6, Fig. 8 | Joint timing-budget view & common-demand crossings | `reproduce/r1_analyses/common_level_budget.py` + `reproduce/family_gap.py` |
| Table 7 | Shift vs. fixed-phase and free-phase RUL dilation (Supp. Figs. S7--S8) | `reproduce/r1_analyses/joint_ar_t5_likelihood.py` |
| Fig. 7 | Calibration and operational scope (Sec. 4.4) | `paper-analysis` branch |
| Table 8 | Held-out simulated FD004/FD002 lag and load-recognition audit | `reproduce/r1_analyses/multi_regime_validation.py` |
| Table 9 (Supp. Table S20) | Centred vs. strictly causal bearing gaps | `reproduce/causal.py` (default `--floor-mode one_sided`; legacy `--floor-mode centred`) |
| Table 10 | Scope and model-departure summary | Synthesis table |
| Fig. 2, Fig. 3, Fig. 9 | Fig. 2 (local information density as a slope-to-noise ratio), Fig. 3 (cumulative information profile), Fig. 9 (cross-unit weight transfer; linear-span leverage in Supp. Fig. S12) | `reproduce/r1_analyses/linear_span_fixed_stats.py` + `paper-analysis` branch |

## Code Map: Theory & Supplementary Parts

| Component | Scope | Offline Verification |
|---|---|---|
| Defs. 1--3, Props. 1--12, Lemmas 1--3 | Core clock theory, distortion certificates, Schur/synergy, Student-t5, AR(1), projection, minimax transfer | Core identities verified in `tests/test_v18_invariants.py` |
| Part S1 | Entry screens, pipeline settings, transfer controls | `paper-analysis` / R1 archive |
| Part S2 | Complete proofs & extensions (Props. S1--S23) | Selected identities in `tests/test_v18_invariants.py` |
| Part S3 | Clock identifiability & reference-trend uncertainty (Props. S24--S28) | R1 archive (acceptance release) |
| Part S4 | Lifetime dilation & RUL tests (Props. S29--S32) | R1 archive (acceptance release) |
| Part S5 | Unified `AR(p)`--spline--`t5` likelihood & order sensitivity (Prop. S33) | R1 archive (acceptance release) |
| Part S6 | Dispersion benchmark, censoring, threshold feasibility | `paper-analysis` / R1 archive |
| Part S7 | Bearing precedence, causal fits, 32-band linear span | `reproduce/family_gap.py`, `reproduce/causal.py`, R1 archive |
| Part S8 | Multi-regime FD004/FD002 load history & 12-rule audit | R1 archive (acceptance release) |

## Key Random Seeds Ledger

| Seed | Usage | Scope |
|---|---|---|
| `20260924` | Per-record surrogate noise floor | Table 5 (`reproduce/family_gap.py` default) |
| `710215` | 20,000-draw paired bootstrap (reset per rig) | Table 5 CIs (`reproduce/family_gap.py` default) |
| `8675309` | Per-record centred vs. causal noise floor | Table 9 / Table S20 (`reproduce/causal.py`) |
| `20260828` | Sequential surrogate floor (`oof="purged", purge=3`) | Table 5 purged-folds row (`family_gap.py --purged`) |
| `20261212` | Synthetic `AR(1)` + `t5` joint-vs-product sweep | Supplement Part S5 |
| `131226` | 4-fold reference AR order selection (3,770 + 100 fits) | Supplement Part S7 |
| `20261215` | Linear-span permuted-row baseline | Supplement Part S7 |
| `814` | 5,000 paired engine draws (fixed-channel gaps) | Supplement Part S8 |
| `251109` | 200,000 paired engine draws (lag-history multiplicity) | Supplement Part S8 |
| `742` | 6-centre k-means & RF/ET load classifiers | Supplement Part S8 |
| `201`, `783` | 30,000 paired engine draws (lagged-state ΔAUC) | Supplement Part S8 |

## Methodological Alignment Notes (R1)

1. **i.i.d. surrogate noise floor (Secs. 3.1 & 3.3)**: `hitiming.profile.floor_level` resamples residuals i.i.d. with replacement. Because i.i.d. resampling breaks serial correlation, it can understate positively correlated `AR(1)` noise variance by roughly `(1 + phi)/(1 - phi)` for `phi > 0`. Manuscript Sec. 3.3 addresses serial dependence, heteroscedasticity, and heavy tails jointly.
2. **Trailing Savitzky--Golay edge amplification & bias (Sec. 5.5; Supp. Parts S1.2 & S7.3)**: Evaluating the quadratic derivative at the right edge in `hitiming.causal._edge_filters` amplifies noise variance up to `16x` relative to a centred window and reverses leading cubic bias from `+h^2 D'''/10` to `-2 h^2 D'''/5`.
3. **Matched one-sided surrogate floor in `causal_profile` (Table 9; Supp. Table S20)**: By default (`floor_mode="one_sided"`), `hitiming.causal.causal_profile` passes i.i.d. resampled residual surrogates through the exact same trailing `_causal_density` operator used on the data. Matching the floor restores pure Gaussian noise (`n = 339`) surviving fraction below `0.90` (vs. `0.91-0.96` under the legacy centred floor) while leaving bearing ages nearly unchanged. Pass `floor_mode="centred"` for backward comparison.
