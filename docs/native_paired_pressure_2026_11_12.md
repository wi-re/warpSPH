# Maintained paired-FP32 fluid pressure

12 November 2026. The ordinary native 2D FP32 surface-aware fluid-pressure
operator now uses high/low FP32 group/neighbor sums, following the maintained
[density](native_paired_density_integration_2026_11_12.md) and
[velocity](native_paired_velocity_2026_11_12.md) reductions. The six published/
reference pressure formulations, gradient/correction laws, kernels, normalization,
traversal, surface switch, final density quotient, wall closures and stage timing
are unchanged. Continuous geometry, support, fields and body controls stay live.
Other dimensions and FP64 retain their original reduction policy. This is an
arithmetic implementation change, without a new stabilizer or guard.

Primal and JVP retain paired primal/tangent sums. Reverse uses the same primal
sum for its final query-density quotient pullback. Nonfinite/intermediate
accumulator overflow replays the original double row; reverse replay suppresses
already-scattered pair gradients and applies the density pullback exactly once.
Empty/excluded query rows still finish the original quotient, preserving exceptional
categories. Core's guarded extreme-denominator forward tangent remains intact.
First-order/selected-branch and legacy raw-FP32 disk/box-table restrictions remain.

## Products, compiler contract and lifecycle

The new `test_nativePairedPressure.py` adds 29 checks: six schemes × CSR/grid
independent rounded-input all-FP64 equation differences and transpose products,
all 15 kernels' pair reductions, and cancellation/intermediate-overflow controls
including density, query/reference pressure VJP/JVP. The frozen research library
also compares directly with the preceding owner. A deliberately broken replay
scatters reverse pairs twice and fails the gradient control by a factor of two;
its source and failure are retained. Budgets and guards are unchanged.

CPU pair outputs require materialization before compensated addition. Forced
inlining without that boundary fails cancellation by 25%; explicit output
rounding repairs the contract but increases isolated CPU cost by 22–33%.
The retained GCC/Clang `noinline` boundary passes the contracts at the smaller
17–20% measured penalty. CUDA already uses `noinline`; its schedule is unchanged.
The existing invalid-normalization test now imports the Warp argument helper only
under the Warp Core backend, retaining all three rejection controls without
importing Warp under the native backend.

| Ordinary rebuilt/installed gate | FP32 passed / skipped | FP64 passed / skipped |
|---|---:|---:|
| Production CUDA | 674 / 26 | 694 / 6 |
| Installed CPU, Warp absent | 655 / 45 | 675 / 25 |

Each gate completes all 700 selected tests without failure. Skips retain existing
FP64-only numerical-difference and CUDA-only capture scopes; FP64 skips the six
FP32-specific cancellation/overflow controls. Tests include actual wall/impact/
impulse products, live pose/bounds, changed-input replay, rebuild and complete
input/Morton restart. Installation uses the normal offline wheel and ordinary
CPU JIT, with package origins/bytes checked and Warp module/distribution absent.
Launch, import and installation gates remain distinct; this does not qualify
higher-order AD, automatic branch changes or long physical inverse objectives.

A hardware capture tags the actual custom-op launch thread, including reverse.
Two normal CSR primal calls, one VJP and one JVP execute **zero counted
DADD/DMUL/DFMA** in the maintained pressure kernels. The old owner counts 182
per primal, 182 reverse and 364 JVP on this seven-query fixture. Nsight's automatic
kernel-name simplification initially erased the qualifying namespace; disabling
renaming repairs instrumentation. Both raw captures and the failed parser remain.

## Physical controls and cost

Research and production each run the same four nx32, 1000-step trajectories to
t=0.25 in FP32/FP64: 512-particle hydrostatic tank and 960-particle filled domain
with translating/rotating square, dx=1/32, support=1/8, dt=0.00025, Fourtakas
delta=0.1 and viscosity alpha=0.01. Frozen inputs, stages, closures and all guards
stay fixed. All density/speed/gap and zero mass-drift controls pass. Eight VisPy
videos decode to 101 frames at 800×704; viewer registrations, progress and active
wall watchdogs are retained. Isolated timing excludes observers, AD and builds.

Production initial/final states, all 101 saved states and final PNGs match the
sealed research candidate byte-for-byte in both precisions. Against the preceding
velocity checkpoint, moving FP32 and both FP64 trajectories are identical. Tank
FP32 has two transient velocity differences: 2.8422e-14 at t=0.0725 and
9.0949e-13 at t=0.2. Positions, density, mass, support and final fields remain
identical. Tank diagnostic changes are at most 4.34e-18 in vrms and 1.19e-20 in
kinetic energy; pressure/density error and slope metrics are unchanged. These
nonidentities remain evidence, without filtering or tolerance changes.

| Production case | FP32 solver ms/step / total s | FP64 solver ms/step / total s |
|---|---:|---:|
| Tank | 10.737 / 11.898 | 13.759 / 14.872 |
| Moving square | 10.314 / 11.525 | 17.160 / 18.353 |

Four matched GPU ABBA rounds, 16 fresh steps/window, identical anchors:

| Case/anchor | Old median ms/step | Paired median ms/step | Paired-round range |
|---|---:|---:|---:|
| Tank initial | 10.2700 | 10.3332 | −1.58% to +1.88% |
| Tank final | 10.2475 | 10.1936 | −2.31% to +0.54% |
| Moving initial | 9.7738 | 9.6563 | −3.58% to +0.38% |
| Moving final | 9.5958 | 9.6188 | −0.43% to +0.88% |

There is no general GPU-step speedup. Separate-process production final medians
are 10.2682→10.1015 ms tank and 9.6617→10.0186 moving; these are not ABBA
speedup estimates. The isolated one-core CPU pressure operator, frozen N512 /
20,708 ascending CSR edges, four ABBA rounds ×32 calls/window, costs
0.4240→0.5024 ms: **17.14–19.66% more** per paired round. CPU cost is an explicit
precision tradeoff, not a claimed improvement or whole-CPU-step measurement.

## Complete FP64 context and build scope

The [PNG/PDF overview](../../warpSPHDevelopment/core/experiments/native-paired-pressure/2026-11-12-r1/fp64-census-overview.png)
compares all reductions. Two accepted steps at the identical final moving anchor:

| Measure | Before paired sums | Density | + Velocity | + Pressure |
|---|---:|---:|---:|---:|
| Double add/multiply/FMA thread instructions | 3,648,288 | 3,023,856 | 2,387,904 | 1,751,952 |
| ATen FP32↔FP64 conversion calls | 176 | 176 | 176 | 176 |
| Converted tensor components | 119,328 | 119,328 | 119,328 | 119,328 |
| Actual FP64-output ATen arithmetic calls | 64 | 64 | 64 | 64 |
| Leaf CUDA kernels | 2,250 | 2,250 | 2,250 | 2,250 |

Pressure removes 635,952 double additions, 26.6% of the preceding instruction
count. All three reductions remove **1,896,336 (52.0%)**. Current DADD/DMUL/DFMA
counts are 381,200 / 358,352 / 1,012,400. Counting FMA twice gives 2,764,352
arithmetic FLOP equivalents for these metrics, excluding comparisons, conversions
and transcendental instructions. The remaining instruction count is topology
1,240,496, search 314,880 and Torch load bookkeeping 196,576. All 12 ordinary
fluid density/velocity/pressure primal row launches count zero double arithmetic.

Actual tensor conversions remain 56 upcasts / 120 downcasts, converting
88,336 / 30,992 components. Actual bool→FP64 casts are **zero**. These are ATen
invocations/components, not all internal machine conversions. Python scalar
metadata is not FP64 tensor arithmetic. Exceptional replay/guarded division can
still execute FP64; other-dimensional operators retain explicit double policy.

Focused candidate CPU/CUDA builds take 8.727/23.550 s; selected CPU call-boundary
variant 9.250 s. Production incremental rebuild: CPU 8.506 s + link 0.501 s;
GPU host 8.255 s + CUDA **127.322 s** + link 0.751 s. Unchanged objects, including
the maintained paired density/velocity owner, are byte-verified against the
preceding receipt. Installed CPU JIT rebuilds its ordinary changed owner and
then hits cache. This is not a cold full build or qualification of the existing
focused-library family exclusions. CUDA template partitioning is the next
bounded build experiment; it must retain the complete operator matrix and flags.

Evidence: `warpSPHDevelopment/core/experiments/native-paired-pressure/2026-11-12-r1`,
with sealed candidate and production phases, baseline/production sources, failed
controls, exact binaries/flags, wheels, installed origins, tests/oracles, raw
profiles/counters and media. Research: `core/research/native-backend/experiments/native_paired_pressure_20261112/r1`.
Baseline frontend `4a526a50`, boundaries `eedb5c4`, Core `02dfc28`, integrators
`33df9b9`. Production GPU SHA256:
`c4c84f5a82b5319662bcfb48db4289cc0315cd562b7b86819964e1710d9a8649`.
No push or main merge; reproduce under new roots, preserving sealed outputs.
Geometry/search/load precision remains open; retain explicit predicate, aggregate,
contact and exceptional precision contracts before extending the next consumer.
