# dynGPUSPH ACSPH reference presets

Plan: [ACSPH_PLAN.md](../../ACSPH_PLAN.md). Bring-up started 2026-10-27.
The reference is a separate executable; warpSPH's ACSPH equations/defaults are
unchanged by this work.

## Source and supplied cases

Local checkout: `/home/lu26029/dev/dynGPUSPH`, commit `2dbc27a` (the
`FSI_devel` paper-era code identified in [the earlier source comparison](DYNGPUSPH_COMPARISON.md)).
The four user-supplied presets live under `tosend/`. Neither that checkout nor
its inputs are edited. The runner copies the six input files it actually reads;
shipped `fluid_final.dat`, `probe.plt` and other results are not used as inputs.
Every copied input, source file and binary has a SHA-256 receipt.

| Preset | Initial fluid | Input spacing | Original endpoint | Dual-time controls |
|---|---:|---:|---:|---|
| `Impact200` | 161,202 | 0.005 | 1 s | dt/dtau 2, log residual −8, cap 200 |
| `LDCAVITY_400_2L_RE1000` | 160,801 | 0.002493766 | 60 s | dt/dtau 2, log residual −6, cap 100 |
| `SquareRotation400_2L` | 160,801 | 0.0025 | 6 s | dt/dtau 10, log residual −6, cap 200 |
| `dambreak_Lobovsky_400_2L` | procedural rectangle | 0.00075 | 2 s | dt/dtau 2, log residual −8, cap 200 |

These controls belong to ACSPH's **dual-time** solve, not a DFSPH divergence
projection. All four select `pmethod=0` (2L pressure diffusion) and h/dx = 2.
Impact is two blocks moving toward each other, without walls/gravity; its
initial gap closes at about 0.1 s. The square carries its supplied negative
pressure field and rotational velocity. Lobovsky starts with hydrostatic
pressure. The cavity starts at rest and ramps a prescribed lid to U=1 over
0.1 s, through `fsi.dat` structure type 7 / marker 10 (`dynbound.cu:159,326`);
the initially zero wall velocity in `boundaries.dat` is deliberate.

**Keep the cavity's two spacings distinct.** Its coordinates span [0,1] with
401 samples per axis (coordinate increment 1/400), but `fluid.dat` specifies
volume spacing 0.002493766 ≈ 1/401. Mass comes from the latter. Reconstructing
the IC solely from its geometric lattice would change the total mass.
The square instead uses coordinate and volume spacing 1/400 and therefore
has the endpoint-inclusive lattice's excess volume. Do not calibrate or relax
either reference IC silently when matching it in warpSPH.

## Build recipe and flags

Tracked tooling: [`scripts/acsph_reference`](../../scripts/acsph_reference).
The script makes an isolated source copy, applies `cuda13.patch`, substitutes
an output adapter, and records the complete compiler/dependency/source recipe.
Local toolkit: CUDA 13.0.48, GCC 13, Blackwell `sm_120`.

```bash
conda activate warp
python scripts/acsph_reference/build.py \
  --out .tmp/dyngpusph-reference --download
```

Defaults can be overridden with `--source`, `--cuda`, `--eigen`, `--cxx` and
`--arch`. The current recipe expects the `2dbc27a` source and an Eigen tree;
its complete Eigen content hash is recorded. CUDA sample headers are pinned
to NVIDIA `cuda-samples/v12.9`, nanoflann to `v1.4.3`, and all downloaded
headers are checked against tracked hashes. Dependencies are not installed
system-wide. An existing source/build directory is never silently replaced.

Base flags: `-std=c++17 -O3 -use_fast_math -arch=sm_120 -DDOF2=1 -DLINEARPG`,
plus the three Eigen flags in the upstream README. **No `SINGLEP`: the supplied
reference runs in FP64.** `DOF2` must have value 1 because upstream mixes
`#ifdef DOF2` with `#if DOF2`. The active pseudo-integrator is hard-coded SSPRK3
with CFL_tau=0.75 in `gpusph3d.cu:905–914`; the old makefile's `RK4` macro has
no active consumers in this checkout and does not select that tableau.

The cavity executable additionally compiles `HashFunctions.cu` with
`NOSLIP` and `LDCAVITY`; these select physical no-slip viscosity and the
cavity's explicit corner-normal rules. Other translation units have no active
consumers of these two macros. Base/free-surface cases use the source's
free-slip handling. `PGTIC`, `PGTIC_2`, `NOSHIFT`, `SHIFTNB` and surface-tension
macros are left off. The presets contain no build manifest proving which TIC
flag produced their shipped results; the present baseline is the supplied
source's unselected-TIC build, not an assertion of exact paper build flags.

Compatibility changes are explicit in the patch:

- Replace removed Thrust base classes/identity and annotation names without
  changing functor arithmetic; supply the absent positive-stride range helper.
- Include missing standard headers and adapt obsolete GPU diagnostic fields.
- Keep the CUDA context alive until local Thrust containers are destroyed.
  The original end-of-main `cudaDeviceReset` causes a modern-Thrust invalid
  free after otherwise completed runs. The startup reset is retained.
- Add per-real-step progress, maximum-speed checking and a bounded-run step
  stop. Add a terminal snapshot even when stopping between output times.

The patch preserves the actual solver, including its `(3/2)` integer-division
quirk, truncated convergence fallback, pressure/velocity JST terms, acoustic
damper, wall position bounce and external shifting. They must be accounted for
in a reference comparison; matching only the published equations is insufficient.
A positive viscosity also remains when input `nu=0` if `alpha>0`:
`nu_eff=max(nu, alpha*h*c0/8)` in 2D (`kernel.cuh:283–288`).
Always compare this effective coefficient with Warp's resolved coefficient,
including when raw native nu is zero. The November8 wedge/column comparisons
accidentally retained preset alpha=.01 while setting only raw nu; their quieter
native circulation is not evidence at equal viscosity. Audit copied inputs before
launching a comparison (DOF2 builds only):

```bash
python scripts/acsph_reference/viscosity_diagnostics.py /path/to/input_values.dat \
  --dx 0.01 --warp-nu 1e-6 --require-match
```

The archived Lobovsky comparison records this mapping in `viscosity-inputs.json`.


## Runs, output and interpretation

```bash
python scripts/acsph_reference/run.py Impact200 \
  --binary .tmp/dyngpusph-reference/build/gpuSph2d \
  --out .tmp/dyngpusph-reference/runs/impact \
  --steps 200 --t-limit 0.12
```

Use `gpuSph2d-cavity` for the cavity. Runs are sequential on one GPU.
`--t-limit` is an explicit input override; particle resolution, mass, initial
fields, tolerances and output cadence stay as supplied. Wall timeout, timeout
without a completed real step, nonfinite-state and maximum-speed stops retain
failure receipts. `result.json` records exit status, every real step, iterations,
dt, step-event time and wall time. The source's event interval includes host
work/launch gaps and output; the historical field name `solver_ms` is **not**
a kernel-only timing. Wall ms/step includes startup, output and teardown.

The TecIO replacement writes full-precision particle snapshots instead of
requiring a proprietary output library. Positions, velocity, pressure, constant
physical density, marker, lambda and auxiliary field retain their source values.
The output volume is **m/rho**, reconstructed from immutable particle masses:
the original `V_d` output buffer is initialized to zero and is not the particle
mass/volume state. No reconstructed quantity is fed back into the solver.
Changing particle membership is refused by this adapter. Kernel sampling
density is a separate diagnostic; constant `rho` does not measure sampling quality.

`run.py` always invokes `render.py` after execution (including retained failed
runs) and checks its exit status. `render.py` uses VisPy/EGL and writes `output.mp4`, initial/final PNGs and
`snapshot-metrics.json`. Colors share fixed ranges across a run. A sample shorter
than the original output cadence has only initial/final frames; these are
startup checks, not evidence of a well-resolved transient or long-time stability.

Local receipts: `.tmp/dyngpusph-reference-2026-10-27/` (preserve with `KEEP`).
The original 20-step impact smoke advanced to t=0.00224026 with unchanged KE
2.015025 and then failed during CUDA teardown; that failed run is retained.
The corrected four-case sample outcomes are in `sample-suite.json` beside the
local receipts. These startup runs record the build flags and input hashes.

`observe_accepted.py --base BUILD_ROOT --out NEW_ROOT` builds a separate
Lobovsky observer for `run.py --accepted-probes`. It records fluid-only pressure
probes after shifting at every accepted step. `audit_reference.py` creates a
separate instrumented build for compiled RK-stage operator dumps. Use the
matching controls from the [archived comparison campaigns](../../../warpSPHDevelopment/core/experiments/frontend-script-retirements/2026-12-19/frontend/scripts/acsph_reference/)
when interpreting those diagnostics.

Before promoting this to a quantitative reference, extend the relevant case
through its discriminating event, verify convergence/cap behavior, and compare
warpSPH using these exact particles, mass, initial pressure/velocity, kernel,
viscosity and wall motion. Do not infer a solver ranking from the startup samples.
