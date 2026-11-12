# Ordinary FP32 velocity diffusion

12 November 2026. Normal 2D FP32 velocity rows now use ordinary balanced additions
over disjoint blocks of eight, sharing the individually qualified
[density helper](native_ordinary_density_2026_11_12.md). High/low arithmetic is
removed from both diffusion modes. Pair formulas, wall closures/stage timing,
live controls, Core precision fixes and first-order restrictions stay unchanged.
FP64 and existing exceptional nonfinite/overflow replay retain their policies.
Other dimensions remain an implementation gap pending qualification, rather than
a conclusion that ordinary FP32 is unsuitable. Primal and JVP share the reduction; reverse scatter stays
unchanged. Pressure is now separately qualified in its
[report](native_ordinary_pressure_2026_11_12.md).

Constructed cancellation/overflow cases do not decide precision feasibility or
justify wider defaults. Analogous cases can defeat FP64. The old synthetic exact
residual requirements are retired and preserved in evidence. One old overflow
input stays finite in the new tree, within one FP32 rounding unit of the old
reference. A separate forced-overflow case verifies existing replay routing only.
Normal physical/AD tolerances and runtime guards are unchanged. Adoption rests
on independent equations, representative physical errors, conservation, AD
consistency and cost.

| Focused rebuilt/installed gate | FP32 passed / skipped | FP64 passed / skipped |
|---|---:|---:|
| Production CUDA | 475 / 20 | 493 / 2 |
| Installed CPU without Warp | 460 / 35 | 478 / 17 |

All 495 selected diffusion/wall/lifecycle checks complete without failures per
gate: independent directional/transpose products, physical branches and kernels,
aliases, CSR/grid, selected changed-input graph replay and complete input/Morton
restart. The offline wheel's origins/bytes and ordinary installed CPU JIT/cache
are verified. Native execution, import freedom and installation are separate gates.

Two research and four production 1000-step tank/moving-square controls retain all
guards and zero mass drift, with matched FP64/half-dt references. Tank density
metric RMS difference from FP64 is 4.53e-8; moving body-load difference is 2.39e-5
versus a 2.99e-3 timestep effect. Several tank FP32 metrics still exceed its
smaller timestep effect; this change does not resolve that existing floor.
No universal accuracy gain or long-horizon qualification is claimed. Six videos
decode to 101 frames each, with progress, watchdogs and viewer registrations.
Production solver ms/step / total s: tank FP32 10.636 / 11.746, FP64 13.723 /
14.834; moving FP32 10.151 / 11.340, FP64 17.100 / 18.306.

Pinned one-core operator cost improves 6.3–7.0% (0.787→0.738 ms/call). Matched
whole-step GPU windows show no consistent gain. Actual CSR primal, VJP and JVP kernels
count zero double arithmetic. The full two-step census remains 1,751,952 counted
double add/multiply/FMA thread instructions and 2,250 kernels: topology 1,240,496,
search 314,880, loads 196,576. Tensor casts stay 176 / 119,328 components;
FP64-output ATen arithmetic stays 64 load calls, bool→FP64 casts zero. Hardware
instructions and tensor invocations are different units; conversion/comparison
and transcendental instructions are excluded from the hardware arithmetic count.
The broad changed CUDA owner still takes 343.4 s to rebuild; no new build gain.

Detailed report, settings, source pins, binaries, failed controls, oracles,
timings/counters and media:
`warpSPHDevelopment/core/experiments/native-fp32-velocity-reduction/2026-11-12-r1/REPORT.md`.
Research: `core/research/native-backend/experiments/native_fp32_velocity_reduction_20261112/r1`.
No push or main merge; frozen prior evidence and the user's Focus block are preserved.
