# DFSPH iteration investigation — 5 November 2026

The previous [plain DFSPH fluid row](dfsph_fluid_matrix_2026_11_05.md) does not
show a general native iteration increase. Every divergence solve takes one
iteration; most density-projection distributions are almost identical. Analytic
hydrostatics is the clear convergence-pattern outlier: native alternates short
and capped solves much longer than Warp, despite using fewer iterations overall.
Budget counts alone obscured that distinction.

The investigation identifies a shared amplification mechanism: a source-sign
switch abruptly discards finite pressure history, while the 100-iteration budget
leaves some solves under-converged. Small arithmetic differences can change the
switch and then persist through subsequent accepted steps. Common-state replays
and an unchanged-tolerance control support this mechanism; no native pressure
operator algebra or particle-kind defect was identified by these tests.

## Full-row work and the hydrostatic control

Mean CD iterations per accepted step, fresh Warp / native:

| Case / wall | Warp | Native |
| --- | ---: | ---: |
| Hydrostatic / particles | 75.13525 | 75.12650 |
| Hydrostatic / analytic | 74.96300 | 70.16850 |
| Marrone / particles | 5.517 | 5.864 |
| Marrone / analytic | 5.898 | 5.722 |
| Sloshing / either wall | 2.015–2.016 | 2.015–2.018 |
| TGV / periodic | 2.008 | 2.003 |
| Shear, periodic vortices, both boxed vortices | 2.000 | 2.000 |
| Wedge / particles | 44.0258 | 44.0260 |
| Wedge / analytic | 44.0242 | 44.0250 |

For analytic hydrostatics, both backends were rerun through the full t=4 endpoint
with a diagnostic ceiling of 512. The original residual target, **1e-4**, the
half-history warm start and physical settings were retained. The maximum actually
needed was **158**, on both backends; 512 was never reached.

| CD ceiling / backend | Mean iterations | Budget terminations / 4,000 steps | Maximum reported residual |
| --- | ---: | ---: | ---: |
| Original 100 / Warp | 74.96300 | 60 | 1.48755e-4 |
| Original 100 / native | 70.16850 | 1,777 | 1.51247e-4 |
| Diagnostic 512 / Warp | 75.22925 | 0 | 9.999995e-5 |
| Diagnostic 512 / native | 75.22825 | 0 | 9.999998e-5 |

Both diagnostic runs complete with finite required fields, unchanged masses and
particle identity/order, zero mass drift, no velocity alarms and no DF/CD budget
terminations. Tail pressure-slope ratios are 1.005424 / 1.004856 and tail maximum
speeds are .0120703 / .0120566 (Warp / native). This control resolves the iteration
pattern difference without relaxing tolerance; it is not a production policy
change or a performance measurement.

## Common-state and causal checks

Twelve completed public integrator calls replay six accepted inputs: states from
both trajectories at steps 4, 100 and 200. Each Warp/native pair has bitwise
identical saved input tensors, freshly rebuilt adjacency and the original dt=.001.
All six pairs have identical DF and CD iteration counts. CD counts are 100, 100,
75 for Warp-source states and 100, 100, 4 for native-source states.

In `modules/dfsph/solver.py`, the nonnegative warm start is retained only where
`source < 0`. At step 4, source differences of about **2.4e-7** flip this mask at
one or two particles. The initial pressure-guess gaps become **.3083 / .1683**.
The pressure operator itself, evaluated at identical iterates, has maximum
`dt² * mean(abs(A_native(q)-A_warp(q)))` of about **5.85e-10** across these
replays, compared with the 1e-4 target. This is a measured bound on the tested
inputs, not a proof for every state.

Replacing only the differing native CD warm-start entries with the guesses from
the identical Warp-input replay leaves the native source and operator unchanged:

| Accepted input at t=.004 | Original maximum output pressure gap | Gap after guess replacement | Reduction |
| --- | ---: | ---: | ---: |
| Warp trajectory | .0989665 | .00222588 | 44.46× |
| Native trajectory | .0490330 | .00269890 | 18.17× |

Both replacements still take 100 iterations. They isolate the warm-start switch
as a substantial amplifier, rather than identifying slower native convergence
on an otherwise identical pressure problem.

## Rejected shortcuts and retained scope

Quarter-second controls retain the original tolerance. Using full previous
pressure instead of half reduces average iterations to about 38, but raises
peak mean pressure to 6.40 / 7.22. Removing only the source-sign gate brings the
backends closer but raises the maximum capped residual to about 1.68e-4, worse
than the original prefixes. Neither modification is adopted. Forcing only the
particle-density sum back to Warp also leaves the native cycling present.

Production numerical sources, warm-start policy, tolerance and budgets remain
unchanged. The maintained analyzer now reports finite post-initial iteration
sample counts, mean, median, p95 and maximum alongside budget counts. Running it
on all 26 previous results preserves every pre-existing metric value. This work
qualifies CUDA FP32 diagnostics; it adds no CPU full-row, HIP runtime or AD claim.
The shared formulation follow-up remains NS-11; impact differences remain NS-12.

Numerical pins: frontend `c37471f`, core `3277efd`; retained native libraries are
the exact previous-row builds. Research source is in external
`core/research/native-backend/experiments/frontend-operators/dfsph-iteration-investigation-20261105/`.
Raw evidence is in `core/experiments/dfsph-iteration-investigation-20261105/`.
`analysis/iteration-study.json`, `iteration-reports/receipt.json`, common-state
tensors, control declarations and queue logs preserve inputs and results.
`analysis/dfsph-iteration-diagnosis.png` presents the distributions and controls.
