# Pressure CUDA build partition

12 November 2026. The maintained surface-pressure CUDA owner now instantiates
FP32 and FP64 in separate translation units, behind the ordinary dispatcher.
Each retains dimensions 1/2/3, CSR32/CSR64/borrowed-grid layouts and primal/VJP/JVP:
all **54 row kernels** remain. The source manifest includes both units. CPU
source, row mathematics, precision guards, compiler optimization/precision flags,
ABI and stage/wall behavior are unchanged. This follows the qualified
[paired-pressure implementation](native_paired_pressure_2026_11_12.md).

## Controlled build experiment

The [PNG/PDF comparison](../../warpSPHDevelopment/core/experiments/native-pressure-build-partition/2026-11-12-r1/build-overview.png)
uses empty, separate JIT caches, one complete pressure library per variant,
MAX_JOBS=4, Torch 2.13/CUDA 13, sm_120 and identical numerical flags. Timings
begin after Python/Torch imports and include owner compilation/link/load.
This is an isolated owner experiment, not a cold full-frontend build benchmark.

| Complete pressure variant | Cold wall s | Process CPU s | Library MB | Fresh-process warm load ms |
|---|---:|---:|---:|---:|
| Monolithic | 116.169 | 126.19 | 3.832 | 25.53 |
| Six scalar/dimension units | 55.947 | 172.95 | 39.864 | 28.07 |
| Two precision units, retained | **71.277** | 151.30 | 3.869 | 25.26 |

The retained split reduces wall time **38.6% (1.63×)** at about **19.9% more
aggregate CPU time** in this single controlled build. It exposes two independent
compiler tasks; it is not a reduction in all compilation work. The six-unit
variant is numerically qualified but rejected for default storage cost. CUDA
resource dumps mark its small images uncompressed; the monolithic and two
precision images are compressed under the same default packing flags. No new
packing, fast-math, optimization or precision flag is introduced.

Maximum child RSS from `/usr/bin/time` is 1,245,144 / 633,260 / 747,712 KiB for
monolithic/six/two units. These are **not aggregate concurrent memory peaks**.
Warm values measure the extension/cache load after imports, not full startup or
first device-kernel latency. Parallelism, compiler memory and cache behavior
remain relevant to whole-project builds. No single-worker speedup is claimed.

The actual maintained incremental CUDA rebuild takes **73.809 s**, including
72.786 s for its longest unit and 0.751 s link. Its unchanged objects are
byte-verified, including the preceding paired density/velocity and pressure host
owners. The CPU library is byte-identical and reused. The earlier 127.322 s
monolithic CUDA-object timing is a separate production receipt; the matched
116.169→71.277 s experiment above is the controlled speed comparison.

## Numerical, lifecycle and installation checks

Both split candidates pass all 700 selected CUDA tests in both precisions:
674/26 passed/skipped FP32, 694/6 FP64, no failures. Direct baseline/monolithic/
split comparisons cover six pressure schemes × CSR/grid × three dimensions in
each precision: **72 checked cases per variant**, with bitwise-identical primal,
JVP and all VJP fields. All 54 kernels have identical reported register, stack,
shared/local and constant-resource allocations. Selected finite-input pressure
primal/VJP/JVP still count zero double add/multiply/FMA instructions in FP32.

The maintained ordinary library separately passes the same 674/694 CUDA checks.
The ordinary offline wheel includes both new CUDA sources and its manifest;
installed CPU passes 655/45 FP32 and 675/25 FP64. Package origins/bytes and
absence of Warp module/distribution are checked. Its unchanged CPU source hits
the normal JIT cache (`ninja: no work to do`). These installation/import checks
are distinct from native launch and numerical scope. No tolerances, guards,
legacy raw-FP32 table restrictions or first-order selected-branch limits change.
Actual live wall/impact/impulse products, changed-input capture/replay, rebuild
and complete input/Morton restarts are included.

Four serial production nx32 tank/moving-square trajectories run 1000 accepted
steps to t=0.25 with the original inputs and settings in FP32/FP64. Initial/final
states, all 101 saved states and final PNGs match the sealed pressure controls
byte-for-byte. The four VisPy videos decode to 101 frames at 800×704; viewer IDs,
progress and watchdogs remain. Timing windows exclude observers and compilation.

Observed solver timing with video/diagnostics (ms/step / total wall s):

| Case | FP32 | FP64 |
|---|---:|---:|
| Tank | 10.590 / 11.711 | 13.747 / 14.849 |
| Moving square | 9.949 / 11.123 | 17.116 / 18.325 |

The preceding pressure checkpoint records tank 10.737/13.759 and moving
10.314/17.160 ms/step. Separate trajectory timings are not speedup estimates.

The isolated two-unit FP32 ABBA medians/ranges are:

| Case/anchor | Monolithic ms/step | Split ms/step | Paired-round range |
|---|---:|---:|---:|
| Tank initial | 10.1919 | 10.1561 | −1.16% to +0.25% |
| Tank final | 10.1676 | 10.2423 | −1.55% to +0.46% |
| Moving initial | 9.7670 | 9.8183 | −0.33% to +1.23% |
| Moving final | 9.8651 | 9.8256 | −1.64% to +1.60% |

There is no consistent whole-step runtime change. The previous pressure CPU
operator tradeoff (+17–20%) remains; CPU numerical code is unchanged.
The complete two-step moving-anchor census stays **1,751,952** counted double
add/multiply/FMA thread instructions, **176** FP32↔FP64 ATen conversions and
**119,328** converted components, **64** actual FP64-output arithmetic calls and
**2,250** leaf kernels. Actual bool→FP64 casts remain zero. All 12 fluid primal
row launches count zero double math. Remaining double instructions are fixed
topology 1,240,496, search 314,880 and load bookkeeping 196,576. These units and
exceptional-operation limits are detailed in the paired-pressure report.

## Evidence and remaining work

Evidence: `warpSPHDevelopment/core/experiments/native-pressure-build-partition/2026-11-12-r1`,
with research variants, production sources, build commands/flags, Ninja/per-TU
logs, resource dumps, binaries, wheel/installed tests, independent oracles,
counters, profiles and media. The baseline manifest pins the immutable sources
in the preceding sealed pressure study; no baseline outputs are overwritten.
Research: `core/research/native-backend/experiments/native_pressure_build_partition_20261112/r1`.
Baseline frontend `fd4a53b6`, boundaries `9b940cc`, Core `02dfc28`, integrators
`33df9b9`. Rebuilt GPU SHA256:
`bc4768f71f2a0ebdb0324ce93fff059d6ce128fa83e5ac25f4bc9cf8c266379f`.
No push or main merge. Reproduce under new roots, preserving all variants.

This does not establish all-family cold-build, HIP, different GPU/compiler or
scaling results. Existing focused GPU-library family exclusions remain. Broader
build partitioning, incremental/cache/prebuilt startup and memory limits need
separate measurements. Next numerical precision work is topology/search/load
bookkeeping, preserving geometric predicates, live controls and exceptional
precision fixes before extending another scheme.
