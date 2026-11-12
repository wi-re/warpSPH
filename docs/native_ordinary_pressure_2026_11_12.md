# Ordinary FP32 fluid pressure

12 November 2026. Normal 2D FP32 pressure primal, VJP and JVP rows now use ordinary
balanced additions over disjoint blocks of eight. High/low arithmetic is removed
from all three scoped fluid reductions: [density](native_ordinary_density_2026_11_12.md),
[velocity diffusion](native_ordinary_velocity_2026_11_12.md) and pressure. Pair
formulas, pressure schemes, the density quotient, live controls, wall closures
and stage timing stay unchanged. Existing pair materialization/scheduling is
retained; CPU inlining remains a separate performance choice.

Adoption uses independent equations, representative physical errors/conservation,
AD consistency and cost. Constructed cancellation/overflow is not a feasibility
gate or justification for wider defaults; FP64 has analogous finite-precision
limits. Retired exact-residual controls are preserved in evidence. A separate
forced-overflow test checks existing replay and prevents duplicate reverse
scatter, including quotient/JVP routing. Normal numerical budgets, guards,
Core precision fixes and legacy raw-FP32 table restrictions are unchanged.
Other dimensions remain unconverted pending individual qualification; this is
an implementation gap, not a conclusion that ordinary FP32 is unsuitable.

| Combined rebuilt/installed gate | FP32 passed / skipped | FP64 passed / skipped |
|---|---:|---:|
| Production CUDA | 679 / 26 | 702 / 3 |
| Installed CPU without Warp | 660 / 45 | 683 / 22 |

All 705 selected pressure/diffusion/wall/lifecycle checks complete without
failures per gate. They retain independent directional/transpose products,
CSR/grid and aliases, selected changed-input graph replay, rebuild and complete
input/Morton restart. Ordinary installed wheel/JIT/cache and exact package
origins/bytes are verified; native execution and import absence are separate gates.

Two research and four production 1000-step tank/moving-square runs retain all
guards and zero mass drift, with matched FP64/half-dt controls. Moving body-load
metric RMS error is 2.44e-5 versus a 2.99e-3 timestep effect. Tank momentum and
pressure-metric differences from FP64 are 1.62e-6 / 1.78e-5, versus the preceding
1.41e-6 / 1.64e-5: the existing FP32 floor remains, with no universal accuracy
gain claimed. Six videos decode to 101 frames each, with progress/watchdogs and
viewer registrations. These short controls do not qualify long inverse tasks.
Production solver ms/step / total s: tank FP32 10.618 / 11.743, FP64 13.874 /
14.994; moving FP32 9.997 / 11.176, FP64 17.103 / 18.339.

Pinned one-core pressure cost improves 11.1–12.6% versus paired (0.509→0.450
ms/call). Matched GPU step windows show no consistent gain. Actual CSR primal,
VJP and JVP kernels execute zero counted double arithmetic. The full common
two-step total stays 1,751,952 DADD/DMUL/DFMA thread instructions / 2,250 kernels:
topology 1,240,496, search 314,880, loads 196,576. Tensor casts stay 176 calls /
119,328 components; FP64-output ATen arithmetic stays 64 load calls; bool→FP64
casts are zero. Tensor invocations and hardware instructions are different units;
conversions/comparisons/transcendentals are excluded from this arithmetic count.

The existing two-precision CUDA partition is retained, with all 54 row kernels.
Observed incremental CPU owner rebuild is 8.5 s; GPU host 8.5 s plus parallel
float/double units 70.3/71.0 s, then link. No new build-speed gain is claimed.
Detailed report, pinned settings/sources, binaries, failed controls, raw counters,
timings/oracles and media:
`warpSPHDevelopment/core/experiments/native-fp32-pressure-reduction/2026-11-12-r1/REPORT.md`.
Research: `core/research/native-backend/experiments/native_fp32_pressure_reduction_20261112/r1`.
No push or main merge; preserve frozen prior evidence and the user's Focus block.
