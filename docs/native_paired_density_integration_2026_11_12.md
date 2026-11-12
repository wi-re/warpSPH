# Maintained 2D paired-FP32 density reduction

12 November 2026. The qualified [research density candidate](native_paired_density_2026_11_12.md)
is now integrated into the ordinary native delta-SPH operator. The only numerical
change is the scalar neighbor/group accumulation for **2D FP32 density diffusion**.
All eight density schemes and 15 fluid kernels retain their pair formulas.
FP64, other dimensions and velocity/pressure reductions retain their existing
precision policies. Core precision fixes and legacy raw-FP32 boundary-table
restrictions are unchanged.

`DensityPairSum` in `nt_density_products.h` follows the reference additive
high/low FP32 arithmetic, preserving its association. Primal and JVP use the same
local/outer reduction; reverse scatter stays unchanged. Nonfinite/intermediate
or result overflow explicitly replays the original FP64 row. This is an isolated
exceptional control, not an always-on double sum. Continuous query/reference
positions, support, masses, fields, domain and wall/body controls remain attached.
Selected discrete branches, regularized Jacobian contracts, first-order-only AD
and existing numerical budgets remain unchanged.

## Production and installed qualification

The maintained header was actually rebuilt, with the original CPU/CUDA flags.
New production libraries replace the changed translation units and relink
byte-pinned unchanged objects from the preceding qualified library. GPU tests
load this new ordinary operator namespace and call the normal Python API; they
do not route density through the research namespace. The focused GPU library
retains the earlier family exclusions; this is not an all-family CUDA build.

| Gate | FP32 passed / skipped | FP64 passed / skipped |
|---|---:|---:|
| Rebuilt production CUDA | 436 / 20 | 454 / 2 |
| Ordinary installed CPU, Warp absent | 421 / 35 | 439 / 17 |

All 456 selected tests complete with no failures in each gate. Skips retain
precision-specific numerical and CUDA-only contracts. The suite includes density
and unchanged velocity products, first-order wall/impact products, aliases,
CSR widths/sparse rows, prebuilt/implicit grids, changed-input graph replay and
complete input/Morton restart. Matched all-FP64 references retain the existing
limits on direct FP32 trajectory differences and long inverse objectives.

The new maintained `test_nativePairedDensity.py` adds 33 checks: independent
rounded-input equation differences and transpose products across all eight 2D
schemes and CSR/grid; independent `math.fsum` of actual pair values for all 15
kernels; and actual scalar cancellation/intermediate-overflow controls. Plain
FP32 fails both latter controls. The overflow fixture first failed because a
Python integer exceeded Torch's scalar-int conversion range; its exact failed
source/log/XML and explicit floating-input repair are retained. No numerical
operator or tolerance was changed to repair that harness failure.

An ordinary offline wheel is installed in the private environment without a Warp
module or distribution. All package origins and wheel bytes are checked. The
normal CPU JIT rebuilds the changed installed header's owner and then uses cache
hits; it is not replaced with a numerical or loader shim. Unchanged C++ file
mtimes are restored only when bytes match; the changed header remains changed.
Separate reference/installed cache copies preserve the frozen baseline caches.
Import absence, native launch ownership and installation are separate checks.

## Real trajectories and counters

The production library completes four serial 1000-step nx32 tank/moving-square
runs in FP32 and FP64, with the original rounded inputs and dt=0.00025 to t=0.25.
All guards pass, mass drift is zero, and all initial/final states plus 101 saved
states are byte-identical to the sealed research controls. All final PNGs are
also byte-identical to those inspected oracles. Four VisPy videos decode to 101
frames at 800×704; viewer IDs, streamed progress and watchdogs are retained.
No model, wall closure, stage or physical metric changes follow from integration.

Observed solver/total wall time with video and diagnostics:

| Case | FP32 solver ms/step / total s | FP64 solver ms/step / total s |
|---|---:|---:|
| Tank | 10.804 / 11.940 | 13.827 / 14.949 |
| Moving square | 9.978 / 11.134 | 17.178 / 18.385 |

Separate-process, final-anchor cost medians are 10.524→10.392 ms/step tank and
9.722→9.530 moving. These are not ABBA speedup estimates. The research checkpoint's
matched ABBA windows show approximately unchanged step cost within ±1–2% variation.
No material speedup is claimed for this precision change.

The rebuilt production hardware census **exactly matches** the qualified
candidate: 2,250 kernels and 3,023,856 counted DADD/DMUL/DFMA thread instructions
over two accepted moving-square steps. This is down from 3,648,288 before the
change: 624,432 fewer double additions, **17.1% of counted total double math**.
The four 2D FP32 scalar-density launches execute zero counted double arithmetic;
this input does not take the explicit overflow fallback.

Actual ATen FP32→FP64 / FP64→FP32 conversions remain 56 / 120 calls, converting
88,336 / 30,992 tensor components. Actual ATen bool→FP64 casts are **zero** in
this fixture. FP64-output ATen arithmetic remains 64 calls, all load bookkeeping.
These counts exclude native machine-level casts. The hardware census counts
predicated-on add/multiply/FMA thread instructions, excluding comparisons,
conversions and transcendentals; Python scalar metadata is not counted as actual
FP64-output arithmetic.

Remaining measured double math is velocity diffusion 635,952 additions, pressure
635,952 additions, boundary fixed topology 1,240,496 arithmetic instructions,
search coordinates 314,880 and Torch loads 196,576. Continue one reduction at a
time; robust predicates, loads and normal/contact policies need independent
qualification and cannot be blindly cast.

## Build and provenance

Production rebuild times: CPU translation unit 13.508 s + link 0.501 s; GPU host
unit 13.758 s + CUDA unit **338.695 s** + link 0.751 s. Unchanged objects are reused
and hashed, so these are incremental owner rebuilds, not cold full frontend
builds. The ordinary installed CPU owner rebuild is about 13.4 s. The old broad
build log has a 412.658 s record for this CUDA unit under different contention;
that is not a matched build-speed comparison. The research consumer's 43.207 s
restricted CUDA rebuild demonstrates scope cost; general build partitioning and
cold/cache/prebuilt startup remain open.

Evidence: `warpSPHDevelopment/core/experiments/native-paired-density/2026-11-12-r1`.
Research: `core/research/native-backend/experiments/native_paired_density_20261112/r1`.
Both retain 2045 runtime source files, the exact patch, tests, wheel/installed
origins, build commands and reused-object hashes, binaries, independent oracles,
raw profiles/counters, media and failed controls. Sources start at frontend
`f4f88ae5` plus the pinned patch, boundaries `eedb5c4`, Core `02dfc28` and integrators
`33df9b9`. The rebuilt GPU library SHA256 is
`134f9bd8b07e8478c2016f2a6263c67bc9b8c57fed35a97d31f79473a9c7ccfb`.
No push or main merge. Use new reproduction roots and preserve sealed receipts.
