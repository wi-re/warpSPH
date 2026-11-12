# Ordinary FP32 density reduction

12 November 2026. Stable ordinary FP32 is the default; paired/high/low arithmetic
requires a demonstrated, isolated need. FP64 is an accuracy reference, not a
bitwise target. This supersedes the density accumulator policy in the
[preceding rollout](native_paired_density_integration_2026_11_12.md). Velocity
diffusion and pressure are now separately qualified in the linked
[velocity](native_ordinary_velocity_2026_11_12.md) and
[pressure](native_ordinary_pressure_2026_11_12.md) reports. No paired load
bookkeeping was added.

Only the 2D FP32 scalar density neighbor/group reduction changes. It uses
ordinary balanced additions inside contiguous blocks of eight, then ordinary
sums of completed blocks/groups. Partials contain disjoint terms, not residuals.
This is local pairwise summation, not a global logarithmic tree; see Higham,
[The Accuracy of Floating Point Summation](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf),
sections 2–3. No method guarantees accurate relative residuals for severely
ill-conditioned sums.

Primal and JVP share that reduction; reverse scatter stays unchanged. Pair
formulas, wall closures/stage timing, live controls, Core precision fixes,
first-order restrictions and legacy raw-FP32 table guards remain unchanged.
Other dimensions remain unconverted pending individual qualification, an
implementation gap rather than a precision-feasibility conclusion. Existing FP64
policies and exceptional FP64
replay for nonfinite/intermediate/result overflow remains; no compensation was
added to ordinary rows.

Constructed cancellation/overflow cases document arithmetic limits or guard
routing; they do not decide FP32 feasibility or justify wider defaults. Analogous
cases can defeat FP64. The old exact-residual requirement is retired; its failed
controls remain in external evidence. The overflow test checks the existing
exceptional-replay contract only. Ordinary accuracy is assessed with independent
equations, representative physical errors, conservation, AD consistency and cost.
All normal physical/AD tolerances and runtime guards stay unchanged.

| Actual rebuilt/installed gate | FP32 passed / skipped | FP64 passed / skipped |
|---|---:|---:|
| Production CUDA | 681 / 26 | 702 / 5 |
| Installed CPU without Warp | 662 / 45 | 683 / 24 |

All 707 selected checks complete without failures per gate, including independent
equation/directional/transpose products, aliases, CSR/grid, selected changed-input
graph replay and complete input/Morton restart. Wheel bytes/origins are verified;
ordinary installed JIT rebuild/cache, native execution and import freedom are
separate checks. Four additional recorded 1000-step tank/moving-square runs pass
guards and physical controls against matched FP64/half-dt references. These
short controls do not qualify arbitrary cancellation or long inverse objectives.

Pinned one-core density cost improves 5.4–7.2% versus paired (0.795→0.750 ms/call).
Matched whole-step GPU windows show no consistent gain. Production trajectory
solver ms/step / total s: tank FP32 10.693 / 11.830, FP64 13.790 / 14.893; moving
FP32 10.051 / 11.218, FP64 17.084 / 18.274. All videos have 101 decoded frames.
The density CUDA owner still takes 351.7 s to rebuild; the pressure partition
build gain does not solve this separate scope cost.

Actual density CSR primal/VJP/JVP each execute zero counted double arithmetic. The common
two-step moving-anchor total remains 1,751,952 DADD/DMUL/DFMA thread instructions,
2,250 kernels; topology 1,240,496, search 314,880, loads 196,576. This iteration
removes unnecessary paired arithmetic, without another double-count reduction.
Actual tensor casts remain 56 FP32→FP64 / 120 reverse, 119,328 total components;
FP64-output ATen arithmetic remains 64 load calls; bool→FP64 casts are zero.
Hardware instruction and tensor invocation units differ; conversions/comparisons
and transcendentals are excluded from the double-arithmetic hardware count.

Detailed report, pinned sources/settings, binaries, failed controls, numerical
oracles, raw timing/counter captures and media:
`warpSPHDevelopment/core/experiments/native-fp32-density-reduction/2026-11-12-r1/REPORT.md`.
Research: `core/research/native-backend/experiments/native_fp32_density_reduction_20261112/r1`.
No push or main merge. Preserve frozen prior evidence and the user's Focus block.
