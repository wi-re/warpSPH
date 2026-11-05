# Full Sun delta+ fluid row — 5 November 2026

All eight supported full-resolution CUDA cases complete on native core + frontend
and fresh all-Warp. Seven unsupported slots retain their original declarations.
The user accepted this native delta+ outcome on 5 November: keep the implementation
for the tested row. Sloshing has a lower measured pressure-trace error and visually
reduced late oscillations; matching Warp trajectories is not an acceptance gate.
The oscillation reduction is a visual observation, not a separately quantified
metric. The cause of the remaining impact-history differences is unestablished;
detailed attribution remains a non-blocking numerical follow-up (NS-10).
No production code, numerical tolerance, physical preset or outcome-driven setting
was changed for this study. Native SPH remains mixed execution.

All 16 calls reach their original endpoints with finite position, velocity,
density, mass, support and pressure fields; densities/masses/supports remain
positive. Fluid mass drift and velocity-alarm counts are zero. All eight
historical raw-series hashes match their preserved receipts.

Numerical sources: frontend `2c265e6`, core `3277efd`, frozen from clean checkouts.
Exact retained libraries have an empty source diff from their qualified build
pins; source archives, library hashes, dependency sources and per-worker actual
dispatch are retained. Every fresh Warp control records zero native calls.
Diagnostic simulation wall times are not matched steady-state performance results.

## Established final-table scores

These reuse `plot_fluidMatrixRanking.measured_loss` directly. Lower is better
within each declared criterion. Scores have different definitions by case;
vortex energy loss is the maintained retention proxy, not analytical accuracy.

| Case | Historical Warp score [%] | Fresh Warp score [%] | Native score [%] | Native minus fresh [percentage points] |
| --- | ---: | ---: | ---: | ---: |
| tgv | 0.011853057 | 0.01215051 | 0.012007715 | -0.0001427947 |
| decayingVortices | 86.841987 | 86.846928 | 86.853211 | +0.006282588 |
| shearDecay | 0.0065413492 | 0.0065145031 | 0.0065163664 | +1.863242e-06 |
| boundedVortices | 85.489029 | 85.512559 | 85.507011 | -0.005548326 |
| marrone31 | 32.70545 | 32.989253 | 33.192822 | +0.2035682 |
| sloshing | 161.69491 | 157.35758 | 138.76087 | -18.59671 |
| hydrostatic | 0.5934146 | 0.57848055 | 0.59763746 | +0.01915691 |
| englishWedge | 0.57319617 | 0.5491502 | 0.54116507 | -0.007985138 |

TGV/shear use energy-decay curve error; vortices use energy loss. Marrone uses
P1/P2 pressure error against coarse Buchner digitization. Sloshing uses the full
measured pressure-trace error, with matched 10 ms smoothing and timing included.
Hydrostatic/wedge use the established worst normalized rest-state diagnostic.

Native sloshing is closer to the experimental pressure trace than fresh Warp
(138.76% versus 157.36% error), while both errors remain large. Marrone scores
(33.19% versus 32.99%) are close relative to the coarse experimental reference.
These results support keeping native within this tested scope without assuming
Warp is an exact physical solution or native is universally more accurate.
The scalar diagnostics below are complementary.

## Derived-value backend differences

Percent change is `100*(new-reference)/abs(reference)` for the stated derived
value, not a pointwise particle-field error or an exact-match gate. Historical
comparisons include shared numerical changes. Fresh paired runs isolate backend
selection, including backend-dependent initialization. All runs keep the original
full resolutions and physical endpoints.

| Case | Metric | Historical Warp | Fresh Warp | Current native | Native / fresh change | Native / historical change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tgv | K/K(0) | 0.81891032 | 0.81892013 | 0.81891341 | -0.000820693% | +0.000376401% |
| decayingVortices | K/K(0) | 0.13158013 | 0.13153072 | 0.13146789 | -0.0477652% | -0.0853027% |
| shearDecay | Fitted viscosity | 0.018502703 | 0.018502731 | 0.01850273 | -3.23223e-06% | +0.000144214% |
| boundedVortices | K/K(0) | 0.14510971 | 0.14487441 | 0.14492989 | +0.0382975% | -0.123917% |
| marrone31 | Final K | 0.48470202 | 0.49910895 | 0.49393058 | -1.03752% | +1.90397% |
| sloshing | Final K | 0.023662528 | 0.022625942 | 0.021289766 | -5.9055% | -10.0275% |
| hydrostatic | Tail pressure slope ratio | 1.0059341 | 1.0057848 | 1.0059764 | +0.0190467% | +0.00419796% |
| englishWedge | Tail pressure slope ratio | 1.005732 | 1.0054915 | 1.0054117 | -0.00794153% | -0.0318486% |

The historical wedge has different initialized particle fields and is contextual
evidence. Primary fresh native/Warp initial fields are audited by kind and UID;
ambiguous identities are reported rather than silently aligned. Endpoint field
differences are retained as diagnostics without forcing historical agreement.
Marrone/sloshing primary initial fields match exactly. TGV relaxation and
vortex velocity sampling include small backend-dependent initialization
differences; the audit retains their absolute magnitudes.

Marrone and sloshing use final kinetic energy because initial kinetic energy is
zero. These are dissipative/driven WCSPH cases, not closed total-energy residuals.
Sun frozen diffusion is retained. Shifting is active in TGV, vortex cases,
Marrone and sloshing; the established shear/hydrostatic/wedge controls disable it.
Sloshing uses Wendland4; other cases use Wendland2, all with n_h=4 and FP32.

## Impact histories and pressure sensors

| Case | Native / fresh Warp K-history relative L2 | Maximum absolute K difference | Time | Difference / peak reference K |
| --- | ---: | ---: | ---: | ---: |
| marrone31 | 1.24124% | 0.0913429 | 2.0253511 | 8.6581% |
| sloshing | 8.54262% | 0.0050082 | 5.6486 | 14.5541% |

History L2 uses linear interpolation to the union of accepted diagnostic clocks
and time-integrated squared differences. Peak excursions remain explicit even
when endpoint or integrated metrics are closer.

Sloshing uses the maintained 10 ms Gaussian smoothing and three complete impact
windows. The primary wall reading is Tait pressure derived from a wall-particle
density; the Gaussian fluid probe is an independent spatial observation.

| Estimator / impact | Fresh Warp [Pa] | Native [Pa] | Change | Peak-time change [ms] |
| --- | ---: | ---: | ---: | ---: |
| sensorPressure / 1 | 2886.87 | 3681.17 | +27.5139% | -2 |
| sensorPressure / 2 | 5653.65 | 4809.49 | -14.9312% | +9 |
| sensorPressure / 3 | 4444.92 | 4312.4 | -2.98143% | +5 |
| sensorPressureProbe / 1 | 8311.37 | 5107.68 | -38.5458% | +8 |
| sensorPressureProbe / 2 | 10093.6 | 5364.57 | -46.8516% | +20 |
| sensorPressureProbe / 3 | 4582.74 | 4235.73 | -7.572% | +6 |

The completed native sloshing run preserves UID/kind order and fixed boundary
positions, ruling out a stale sensor index in that run. Large differences in both
estimators remain material; opposite changes in the two estimators are not a
single pressure-scale mismatch. Their numerical cause is not established.

Optional future attribution can capture common accepted states before the first
sloshing impact and replay boundary density/EOS, surface classification, diffusion,
pressure force and shifting separately. This belongs to NS-10 and does not block
acceptance of this row. Chaotic amplification is a possible explanation, not an
established cause. Acceptance does not extend to unsupported routes or other
methods' fluid rows.

## Retained evidence

Research sources: `core/research/native-backend/experiments/frontend-operators/delta-plus-fluid-matrix-20261105/` in the development workspace. Raw evidence:
`core/experiments/delta-plus-fluid-matrix-20261105/`. The protocol pins source
and library receipts. `analysis/matrix-case-scores.csv`, `row-summary.csv`, `derived-differences.csv`,
`curve-differences.csv`, `sloshing-peaks.csv` and `backend-and-field-audit.json`
preserve values and qualifications. `delta-plus-row-comparison.png` and
`delta-plus-impact-curves.png` provide the visual comparisons.

Recompute with the retained `analyze_delta_plus_matrix.py` and
`audit_delta_plus_matrix.py`; these only read saved physics. Historical raw inputs
are unchanged. No native AD, CPU full-row or HIP runtime qualification is added
by this CUDA campaign.
