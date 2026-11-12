# Maintained paired-FP32 velocity diffusion

12 November 2026. The ordinary native 2D FP32 delta-SPH velocity reduction now
uses the same qualified high/low FP32 arithmetic as the
[density reduction](native_paired_density_integration_2026_11_12.md). Only the
neighbor/group sum changes. The inviscid/viscous laws, approach-only branch,
Morris overwrite and its retained reverse trace, kernels, normalization,
regularized Jacobians, traversal/group order and wall/stage timing are unchanged.
Other dimensions and FP64 retain their existing precision policies. No new
force, filter or density guard is introduced.

Primal and JVP retain high/low sums for both components; reverse scatter is
unchanged. If any component overflows or becomes nonfinite, the original entire
FP64 vector row is replayed. Continuous query/reference geometry, support,
masses, density, velocity, correction and body controls remain attached.
Core's existing extreme-denominator division fix is preserved: its guarded
forward tangent can use FP64 when a finite FP32 denominator's square overflows
or becomes subnormal. The ordinary-input census below does not qualify every
exceptional input as free of double arithmetic. First-order/selected-branch and
legacy raw-FP32 boundary-table restrictions are unchanged.

## Qualified production and installed owner

The header is actually rebuilt and linked into the ordinary operator namespace.
The new maintained `test_nativePairedVelocity.py` supplies 33 checks: independent
rounded-input equation directional differences and transpose products for eight
flag combinations and CSR/grid, all 15 kernels' pair-sum controls, and actual
vector cancellation/intermediate-overflow controls. Existing alias, sparse/width,
physical-branch, regularization, capture/replay and wall/restart tests are retained.
The GPU implementation is not routed through the research namespace during
production qualification. The installed wheel rebuilds through its normal CPU
JIT and then hits cache; package origins/bytes and absence of Warp are verified.

| Gate | FP32 passed / skipped | FP64 passed / skipped |
|---|---:|---:|
| Rebuilt production CUDA | 469 / 20 | 485 / 4 |
| Ordinary installed CPU, Warp absent | 454 / 35 | 470 / 19 |

All 489 selected checks complete without failures in each gate. FP32 skips are
FP64 numerical-difference contracts; CPU additionally skips CUDA replay. The
FP64 runs skip four FP32-specific cancellation/overflow controls. The source
includes no tolerance or precision-guard relaxation. Actual analytic wall/impact
products, live controls, changed-input replay and complete input/Morton restart
are included. Matched all-FP64 references retain existing direct-FP32/long-objective
limits. Import absence, launch ownership and installation remain separate gates.

A local hardware audit tags the actual autograd launch thread. Two ordinary
CSR primal calls, one reverse and one JVP execute **zero counted DADD/DMUL/DFMA**
in the maintained 2D FP32 velocity kernels. The previous primal and JVP execute
182 each in this small seven-query fixture; reverse already executes zero.
The first capture tagged only the main thread and missed VJP launches. Its
failed source/raw capture and the corrected worker-thread capture are retained;
this was an instrumentation failure, not a missing numerical reverse.

## Physical comparison

Research and rebuilt production each run the same four serial nx32 tank/moving
square trajectories in FP32/FP64: 512/960 particles, original rounded inputs,
dx=1/32, support=1/8, dt=0.00025, 1000 accepted steps to t=0.25, unchanged
Fourtakas delta=0.1 and viscosity alpha=0.01. All mass, density, speed and gap
guards pass. Eight VisPy videos decode to 101 frames at 800×704, with viewer IDs,
streamed progress and active-wall watchdogs. Performance windows omit observers,
AD and compilation.

Production initial/final states and all 101 saved states are byte-identical to
the sealed velocity research candidate in both precisions. Every final PNG also
matches its inspected oracle. Against the preceding density-only implementation,
the moving-square FP32 and both FP64 trajectories are fully identical. Tank FP32
has one saved velocity snapshot differing by at most **8.4703e-22**, at t=0.0025;
all positions/densities/supports/masses and the final state are identical. Thus
full transient bitwise equality is explicitly false for that control. Selected
physical diagnostics, including tank pressure/residual speed/support and moving
density/force/torque, are unchanged. The tiny difference is retained, not filtered
or used to select a stabilizing modification.

Observed production solver/total wall time with video/diagnostics:

| Case | FP32 solver ms/step / total s | FP64 solver ms/step / total s |
|---|---:|---:|
| Tank | 10.783 / 11.905 | 13.993 / 15.110 |
| Moving square | 10.031 / 11.239 | 17.063 / 18.249 |

## Complete count and cost context

The [PNG/PDF overview](../../warpSPHDevelopment/core/experiments/native-paired-velocity/2026-11-12-r1/fp64-census-overview.png)
separates instruction counts, conversion components and CPU cost. Identical final
moving-square anchor, two accepted steps, 960 particles:

| Measure | Before paired sums | Paired density | + Paired velocity |
|---|---:|---:|---:|
| Counted double add/multiply/FMA thread instructions | 3,648,288 | 3,023,856 | 2,387,904 |
| ATen FP32↔FP64 conversion calls | 176 | 176 | 176 |
| Converted tensor components | 119,328 | 119,328 | 119,328 |
| FP64-output ATen arithmetic calls | 64 | 64 | 64 |
| Leaf CUDA kernels | 2,250 | 2,250 | 2,250 |

Velocity removes **635,952 double additions**, 21.0% of the preceding counted
total. Together the two reductions remove 1,260,384, or 34.5%. Current DADD/DMUL/
DFMA totals are 1,017,152 / 358,352 / 1,012,400. Remaining counted double math is
pressure 635,952, boundary fixed topology 1,240,496, search 314,880 and Torch load
bookkeeping 196,576. The changed density/velocity primal rows execute zero counted
double arithmetic for this input.

Actual ATen conversions remain 56 upcasts / 120 downcasts, converting 88,336 /
30,992 components. Actual bool→FP64 casts are zero. These are tensor-level counts,
not all native machine conversions. Hardware counts are predicated-on thread
instructions, excluding comparisons, conversions and transcendentals. Python
scalar metadata is not actual FP64-output tensor arithmetic.

Four matched ABBA rounds, 16 fresh steps/window, common initial/final anchors:

| Case/anchor | Old median ms/step | Paired median ms/step | Paired-round change range |
|---|---:|---:|---:|
| Tank initial | 10.4051 | 10.2065 | −4.03% to +0.55% |
| Tank final | 10.2587 | 10.1716 | −1.38% to +1.26% |
| Moving initial | 9.7940 | 9.8263 | −0.57% to +0.49% |
| Moving final | 9.5846 | 9.5723 | −0.79% to +1.38% |

These give no general whole-step speedup. Production separate-process final
medians are 10.3241→10.4546 ms tank and 9.7580→9.6113 moving; those are not ABBA
speedup estimates. Fewer double instructions leave the launch/cast counts intact.

A separate one-core CPU public-operator control uses the frozen tank fields,
N512 / 20,708 ascending CSR edges, four ABBA rounds ×32 calls/window, no AD or
trajectory in timing. Density medians are 0.7391→0.7715 ms/call; velocity
0.7477→0.7987. Paired-round penalties are **4.30–5.81% density** and
**5.66–7.49% velocity**. This is an explicit precision/cost tradeoff, not a CPU
speed improvement or a measured whole-CPU-step regression. The initial CPU
fixture swapped positional support/mass fields and produced self-only neighbors;
its results are rejected and retained. Named fields, >10N edges and nonzero
finite-output checks repair the harness; the physical/derivative fixtures never
used that erroneous constructor.

## Build, evidence and next work

The focused candidate builds in 13.805 s CPU and 30.786 s CUDA, the latter
including its own host objects. Production incremental owner rebuild:
CPU 13.758 s + link 0.501 s; GPU host 13.508 s + CUDA **352.195 s** + link 0.751 s.
Unchanged objects are byte-verified against the preceding production receipt.
This is not a cold full frontend build. The normal installed CPU JIT rebuilds
only the changed owner. The existing focused GPU family exclusions remain;
all-family build/partitioning and cold/cache/prebuilt startup are separate work.

Evidence: `warpSPHDevelopment/core/experiments/native-paired-velocity/2026-11-12-r1`,
with separately frozen `candidate` and `production` phases and baseline/production
source manifests. Research: `core/research/native-backend/experiments/native_paired_velocity_20261112/r1`.
Sources, exact patch, flags, binaries, wheels, installed origins, tests,
independent oracles, raw counters/profiles, failed controls and media are pinned.
Source baseline is frontend `6cd6bd35`, boundaries `eedb5c4`, Core `02dfc28` and
integrators `33df9b9`. The rebuilt GPU library SHA256 is
`a9f117fb5cc8cd9866386cea5d2b54c6b768db2241dad79d331de7757277e39b`.
No push or main merge. Reproduce under new roots; never overwrite sealed controls.

Next qualify the fluid-pressure reduction individually, retaining the known CPU
cost tradeoff and original precision fixes. Geometry/search, load bookkeeping,
normal/contact policies, other dimensions and broader schemes remain open.
