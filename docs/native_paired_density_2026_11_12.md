# Paired-FP32 density accumulation — qualified research consumer

12 November 2026. Owners: [frontend](../NATIVE_FRONTEND_PORT_PLAN.md) and
[performance](../PERFORMANCE_SCALING_PLAN.md). This checkpoint is an executable
research implementation, not yet the maintained default. Next integrate its
qualified 2D FP32 scalar-density reduction and qualify the actual rebuilt and
installed owner. Other reductions retain their precision fixes.

The real delta-SPH Fourtakas consumer passes the paired-FP32 candidate with
**byte-identical hydrostatic and moving-square trajectories** and **17.1% fewer
counted double arithmetic instructions**. Whole-step cost is unchanged within
paired variability. No speedup or general zero-FP64 claim follows.

## Operator and restrictions

The candidate replaces only the serial FP64 scalar-density row accumulation in
`modules/deltaSPH/native/csrc_diffusion/nt_density_products.h`. It uses the additive
high/low FP32 arithmetic already qualified in boundaries' `fluxbridge/_paired_code.py`.
Both the local neighbor group and outer group sum retain high/low components.
Pair fluxes, traversal/group order, smoothing support, regularized kernel
Jacobians, volume/correction fields, stage timing and wall closures are unchanged.
Reverse scatter is unchanged; primal and forward directional reductions use the
same paired addition. Query/reference geometry, support, density, mass, fields,
domain bounds and body controls remain attached.

The isolated CUDA implementation is restricted to 2D FP32 scalar-density
products; other dimensions, velocity diffusion and FP64 dispatch to the original
library. The initial CPU candidate additionally exercised all dimensions. No
Core precision fix or existing tolerance/guard is relaxed. Higher-order,
`torch.func`, moving membership and long-objective qualification are not added.

A nonfinite high/low/result triggers the original serial-FP64 row, evaluated again.
That explicit overflow/nonfinite control is a retained special operation, not
hidden always-on double accumulation. Ordinary profiled density rows execute no
counted DADD/DMUL/DFMA; this does not establish that every possible input is free
of double instructions. The compiled binary contains the fallback.

Independent `math.fsum` controls demonstrate why plain FP32 is rejected:
`[2**24, 1, -2**24]` loses the unit in plain FP32 and retains it in paired FP32.
For `[float32(1e20), 1, -float32(1e20)]`, even serial FP64 loses the unit while
paired FP32 retains it. Universal bitwise agreement with serial FP64 is therefore
not the contract. Intermediate FP32 overflow and nonfinite input controls use
and match the explicit FP64 fallback, including the original nonfinite category.

## Qualification

- Standalone CPU/CUDA sums: cancellation, wide exponents, overflow/fallback,
  rounded-input independent directional differences and transpose products pass.
- Direct old/new dispatch and independent all-FP64 equation differences: 48
  CPU controls per precision, eight density schemes, 1D–3D, CSR/grid. The CUDA
  rollout executes the 16 2D FP32 combinations in the new library; the other
  combinations explicitly retain the original owner.
- Combined CUDA gates: **266 passed / 11 skipped in FP32; 277 passed in FP64**.
  These include actual density products, fixed/prebuilt/implicit grid contracts,
  changed-input graph replay, analytic-wall/impact products and complete
  input/Morton restarts. FP64 controls use the retained original CUDA owner.
- The new harness initially selected the existing FP64 tolerance after upcasting
  FP32 transpose products. Its failed source/log/XML are retained; the repaired
  harness applies the existing FP32 budget. No operator budget was loosened.
- Under Core's native backend, the old tests' `backend='warp'` label does not
  select an independent Warp operator. We do not count that self-comparison as
  Warp parity. Explicit old/new library dispatch and the independent equations,
  directional differences and transpose controls provide the comparisons here.
- Parent runs report `WARP_IMPORTED False`. Launch freedom, import freedom and
  installed-without-Warp remain separate gates. This research binary has not yet
  received a new installed-owner qualification; the maintained impulse checkpoint
  retains its previous installed checks.

## Physical controls

Identical frozen rounded inputs: nx32, 512 tank / 960 moving-square particles,
dx=1/32, support=1/8, dt=0.00025, 1000 accepted steps to t=0.25. The moving box
uses the original angle, translation and rotation, with no gravity. The tank
retains its barotropic hydrostatic initialization. Native fluid/backend settings,
Fourtakas delta=0.1, viscosity alpha=0.01, fresh stages, pressure wall, pinned
contact policy and pressure/viscous load accounting are unchanged.

Six serial runs retain VisPy video, viewer IDs, streamed progress and active-wall
watchdogs. All density/speed/gap/mass guards pass. Each video decodes to 101 frames
at 800×704. All initial/final states and 101 saved states in both candidate FP32
runs are byte-identical to the preceding maintained impulse checkpoint. The old
FP32 and matched FP64 controls also match their frozen oracles. All candidate vs
old physical metric differences are exactly zero, including tank pressure/speed
and moving density/force/torque. Existing FP32 precision floors and the independent
FP64 half-dt control remain visible in `controlled-metrics.png`; no new physical
accuracy improvement is claimed.

Observed solver time with video/diagnostics: tank candidate/old 10.789/10.580 ms
per step, moving 10.103/10.048. Corresponding total wall times are 11.929/11.686 s
and 11.303/11.241 s. These are not isolated performance measurements.

## Cost and complete census context

Four ABBA rounds, 16 fresh steps/window, common initial/final anchors, no
observer/AD/compile in the timed windows:

| Case/anchor | Old median ms/step | Paired median ms/step | Paired-round change range |
|---|---:|---:|---:|
| Tank initial | 10.4949 | 10.5836 | −1.23% to +0.15% |
| Tank final | 10.2712 | 10.2543 | −1.64% to +0.12% |
| Moving initial | 9.8111 | 9.7886 | −1.19% to +0.67% |
| Moving final | 9.6859 | 9.6976 | −1.04% to +0.98% |

Median ratios and paired-round means are different statistics. This evidence
supports no material runtime change. Separate-process matched FP64 final-anchor
medians are 13.7285 ms tank and 16.8309 ms moving; these are not paired speedup
estimates or a universal FP32/FP64 ratio.

Two accepted steps at the identical final moving-square anchor:

| Measure | Previous | Paired density |
|---|---:|---:|
| ATen FP32↔FP64 conversion calls | 176 | 176 |
| Converted tensor components | 119,328 | 119,328 |
| Actual FP64-output ATen arithmetic calls | 64 | 64 |
| Leaf CUDA kernels | 2,250 | 2,250 |
| Predicated-on DADD/DMUL/DFMA thread instructions | 3,648,288 | 3,023,856 |
| Native fluid-row double instructions | 1,896,336 | 1,271,904 |

The reduction removes **624,432 DADD thread instructions**. The four new scalar
rows execute zero counted double arithmetic. Remaining fluid velocity-diffusion
and pressure rows each account for 635,952 double additions. Boundary fixed
topology accounts for 1,240,496 double arithmetic instructions; native search
314,880; Torch load bookkeeping 196,576. The current DADD/DMUL/DFMA totals are
1,653,104 / 358,352 / 1,012,400.

Conversion calls/components are ATen measures, not all native machine-level
conversions. Instruction counts are executed thread instructions, not tensor
calls or general FLOPs; they exclude comparisons, conversions and transcendental
operations. Actual dispatch-output dtypes distinguish FP64 arithmetic from Python
scalar metadata. The old profiler-input predicate is explicitly labelled as
metadata in this study, not presented as executed FP64 math.

## Build evidence and retained sources

CPU consumer build: 14.031 s. The broad CUDA diffusion-family candidate exceeded
its 300 s watchdog in `ptxas`; this is a lower bound, not a completed build time.
The narrowed 2D FP32 CUDA translation-unit rebuild and link took **43.207 s**,
reusing host objects from the earlier attempt. It is not a cold full-consumer
build benchmark. The watchdog left a Torch extension lock; after verifying no
compiler remained, only that disposable lock and its waiting probe were removed
and restarted. Both failed build controls are retained.

Evidence: `warpSPHDevelopment/core/experiments/native-paired-sum/2026-11-11-r1`.
Research: `core/research/native-backend/experiments/native_paired_sum_20261111/r1`.
The study pins 2045 maintained runtime files, original and candidate sources,
compiler flags, binaries, tests, independent reference records, inputs, raw
profiles/counters, videos and failed controls. Canonical source HEADs at start:
frontend `2257c412`, boundaries `eedb5c4`, Core `02dfc28`, integrators `33df9b9`.
Candidate GPU library SHA256:
`5f21255f8e3235d47423e27200cefa47c3771698a19b54561113cd200aa962e5`.
Use new roots to reproduce; do not overwrite sealed receipts or frozen controls.

Next integrate exactly the qualified 2D density reduction, verify rebuilt and
installed ownership and repeat its lifecycle gates before changing velocity or
pressure reductions. Retain robust topology/search, load and normal/contact
precision policies until their own independent contracts are complete.
