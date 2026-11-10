# Native meshless and solve AD qualification — 9 November 2026

This is a separate follow-up to the completed native port. Isolated frontend and
Core branches start at 23de8c7c and c2b8aaf respectively. Boundaries 5ac7bf1 and
integrators 33df9b9 are unchanged. Original checkout changes, the user's Focus
line and prior sealed receipts are preserved. No merge or push occurred.

## Godunov/Inutsuka

The inherited CPU FP32 failures were inaccurate local differentials followed by
cancellation, with a less accurate Warp reference. Independent equations at
identical rounded inputs establish the correction; matching an inaccurate
reference was not the objective. Certified wide local products, wide native
cotangent reduction and the Warp scalar-record snapshot repair qualify both
precisions/devices. Shared 1D viscosity/Hessian products and reconstruction
contact controls have focused independent regressions. See the detailed
[initial diagnosis](native_inutsuka_pullback_repair_2026_11_09.md) and
[refinement](native_godunov_meshless_ad_refinement_2026_11_09.md).

The final Warp update keeps the original `acc += expression` / `acc -=
expression` statements and replaces only their differential. Materializing a
pair temporary for a finite check otherwise prevents CUDA FMA contraction.
An independent cold HLLC control checks unfloored collapsed wave offsets as well
as the separately qualified pressure-floor case. Native HLLC formulas remain
those already qualified in the A1 increment; unsuccessful literal-expression
probes were not promoted. No numerical settings/defaults/tolerances or xfails
were changed.

Final complete owners: CPU 590 FP32/605 FP64 pass (27/12 skips); CUDA 602/617 pass
(15/0 skips). One redundant FP64 subprocess is deselected. Eight affected shared
HLLC CompSPH consumer cases pass per dtype/device; unchanged owners reuse their
existing closeout.

### Primal evidence is not conflated with numerical agreement

CPU sampled ordinary primals were bitwise unchanged in the preceding A1 receipts.
The final CUDA Warp captures keep all sampled non-HLLC primals bitwise: 52
Godunov and 240 Inutsuka tensors per precision. Bounded HLLC stabilization changes
CUDA code generation by a few ulps even when ordinary expressions are restored.
For Warp, 8/60 Godunov tensors differ in either precision; 41/288 FP32 and 46/288
FP64 Inutsuka tensors differ, exclusively solver 5. Maximum absolute differences
are 9.54e-7/1.78e-15 for Godunov and .001953125/1.46e-11 for Inutsuka (the largest
absolute difference is on a large force). Every comparison passes the original
unchanged primal tolerances; the largest fraction of its tolerance budget is
.0164. There is **no claim of bitwise preservation for CUDA HLLC**. Fresh native
forward probes also retain small ordinary HLLC code-generation differences; those
receipts are diagnostic, not independent physical oracles. Stable floor values
and their products have independent-equation tests.

## Actual meshless execution

The production route is ConservedLagrangian stage lifecycle -> prepareStage ->
native Meshless.build -> StepContext.rates -> computeRates -> Core
PreparedLauncher -> moments, gradients, selected limiter and material-aware flux.
The historical exact-delta adapter is not the production RHS.

Native first-order VJP/JVP covers continuous positions, supports, periodic domain
bounds, number volumes, moment inverse/conditioning, reconstruction, limiter,
material gamma, prescribed timestep, MFM/MFV fluxes, conserved updates and the
package-owned Hancock/SSPRK/KDK compositions. MFM's mass rate is exactly zero;
MFV mass exchange, including its active mass cap, is qualified separately.

Supported: full-rank single-population fixed CSR; default closure=none;
orders 1/2; W2/W4/W6/cubic/quintic/B7. Tests cover forced face fallback, area cap,
centred/uncentred choices, mass cap, pressure floors, retry selection, true input
aliases, and two-step temporal maps. Projected closure, deficient-rank geometry,
chunks/distributed execution, automatic timestep selection and other kernels
explicitly reject AD. Public geometry rank checking is eager; graph coverage is
a prepared fixed-rank moments/inverse/gradients/limiter/flux chain.

CSR membership, support admission, periodic winding, extrema, fallback, floors,
positivity and retry selections have selected-branch derivatives. Discrete choices
have no derivative; their continuous arguments remain attached. Extrema retain
the literal last selected sample on ties; scalar min/max retain their second
operand. Timestep is externally supplied, with a continuous tensor derivative;
automatic selection is outside scope.

Expanded tests found a missing 1/h in the fallback radial-g derivative. A separate
CUDA defect came from nested default-initialized AD arrays: NVCC 13.0.48 produced
node indices [-1,0,0] for `Number values[3][1] = {}`. Spurious node-zero adjoints
attached velocity/pressure-gradient accumulators to a position leaf. Explicit
element construction gives [-1,-1,-1]. The maintained constant-field regression
fails all six dtype/dimension cases before repair. Both repairs preserve primals.
The product launcher also uses Torch's current stream and a device guard.

Core 145 pass /4 CUDA graph skips on CPU; 149 pass on CUDA, including aliases.
Frontend consumers 113 pass /4 skips on CPU and 117 pass on CUDA per configured
precision. Actual frontend AD owners 10 CPU/11 CUDA include stage preparation,
tensor gamma/timestep and temporal maps. All 288 sampled native MFM/MFV primal
tensors are bitwise baseline on each device. Scalar-gamma fused primitives have
a separate changed-input stream/capture regression.

## Solve adjoints and ACSPH reuse

Core exports AdjointOptions/Report, ResidualActions, implicitSolve and
fixedIterations. State/parameter JVP/VJP provide explicit transpose actions.
The primal callback is unchanged by the generic adapter. Independently measured
root, tangent and adjoint residuals and negative solver statuses gate the result;
an iteration cap is never a certificate. Transpose solves have their own callback
and preconditioner policy. Default general GMRES does not assume symmetry.

`fixedIterations` differentiates the exact finite algorithm and its initial state.
The implicit rule instead differentiates a sufficiently converged, locally unique
root and has zero warm-start derivative. Nine Core CPU checks pass with one
CUDA-capture skip; all ten pass on CUDA. They cover nonlinear nonsymmetric
Jacobians, directional differences, controlled unrolling, aliases/control
lifetimes, failed primal/adjoint/budget cases, distinct left/right nullspaces,
RHS compatibility, gauges and root/adjoint tolerance sensitivity.

A separate opt-in `modules.iisph.adjoint.solveIISPHImplicit` solves the real native
C F(q) pressure operator with explicit fixed Dirichlet data. It differentiates
geometry, masses/densities, velocity, timestep, rest density, supplied wall
gradient/acceleration and pressure data. Independent dense equations, FP64
directional differences, weighted products and three composed position/velocity/
density-history steps pass both precisions/devices. Production Jacobi and its
clamping are unchanged. Closed periodic singular pressure systems are not
silently treated as constant-gauge problems. Whole-solve capture is unsupported;
convergence verification is eager. Higher derivatives and moving nullspace/rank
contracts are outside this first-order API.

The isolated feasibility check uses actual DualTimeProblem/bdfSource/
positionCoordinates with a small coupled spatial stand-in, pressure gauge and
compatibility multiplier. Both products pass CPU/CUDA FP32/64 for timestep,
body force, histories, previous position step, origin/low part and gauge. It also
shows a small position block can coexist with a large momentum residual.
[The concrete integration path](native_acsph_ad_integration_path_2026_11_09.md)
accounts for all physical residual blocks, BDF history/precision, pressure/contact,
wall closures and surface flags. Full ACSPH/dynGPUSPH spatial-wrapper porting is
outside scope; production behavior and epsilonV stopping are unchanged.

## Distinct evidence gates and provenance

Source Warp-launch rejection, source Warp-import rejection and real normal
installed-without-Warp execution are separate gates: 31 pass /2 CUDA-only skips
per CPU precision and 33 pass per CUDA precision. Expanded Core import checks
cover 145 pass / 4 skips CPU and 149 CUDA; matching-scalar launch checks 65 FP32/69 FP64.
The installed interpreter uses isolation, has no Warp distribution, passes pip
check, and verifies every loaded package module origin. Fresh CPU native JIT was
performed from the installed source. The final normal wheel installation reuses
only verified byte-identical native binaries; CUDA is installed execution with
source-verified artifacts, not a claim of installed-source CUDA recompilation.
All 469 native inputs and 59 frontend transitive Core dependencies are checked.

Fresh complete source builds and hashes are recorded in the handoff. Final GPU
Core f2a8acbbfc32ade08941b5cb9834f421cf2723337b8624e58c211c9eb6a9edce;
frontend aafec49744aca084951f0b15a7199267ffaa1e3cf5e89fda882fb8062ebdbb50.
CPU installed-source binaries: Core b2768f4ab967953263fd28f4fc99e7db9701a4ecfaf7ea229b5ea32391fce51a;
frontend 70fef7a7790e0e50596e759ea8ab27a29413fcf8a3c0f21017ae305809ae6903.
The final verified external receipt is
frontend-native-meshless-solve-ad-20261109/qualification-r1. Earlier a1-cpu-r1,
a1-cpu-r2, a2-cpu-r1 and a3-cpu-r1 receipts/finalizers are untouched. Failed
counterfactuals and abandoned primal probes remain identified as such.

## Bounded overhead measurements

These are historical bounded observations. The [10 November timing audit](native_ad_timing_audit_2026_11_10.md)
shows unmatched protocols/tiny-fixture and contention limits, real reverse-kernel
costs, and a qualified IISPH launch-count reduction. Do not read this table as an
idle CPU/CUDA throughput comparison or stable A1 regression multiplier.

FP32 medians in milliseconds, including primal execution in each product:

| Fixture | Device | Primal | VJP | JVP |
|---|---|---:|---:|---:|
| Inutsuka, small ordinary pair fixture | CPU | .0758 | .4667 | .3834 |
| Same baseline before A1 | CPU | .0703 | .3593 | .3003 |
| Inutsuka | CUDA | .1225 | 12.5320 | 1.3090 |
| Same baseline before A1 | CUDA | .1076 | 6.8617 | .4105 |
| MFM, N=27 D=3 full geometry/order2 | CPU | .4209 | 3.4960 | 2.6279 |
| MFV, same | CPU | .4438 | 3.6650 | 2.7261 |
| MFM, same | CUDA | .5670 | 12.6351 | 2.5086 |
| MFV, same | CUDA | .5592 | 13.7024 | 2.6073 |
| Native IISPH, N=5 | CPU | 3.1163 | 7.2621 | 10.5011 |
| Native IISPH, N=5 | CUDA | 6.5359 | 16.2866 | 16.7854 |

A1 CPU VJP/JVP overhead is 30%/28%; CUDA 1.83x/3.19x. GPU reverse remains costly;
these are local measurements with peer occupancy recorded, not throughput claims
or a tuning campaign. A1 saved tensor storage 1850 bytes is unchanged; CUDA VJP
peak Torch allocation increment 20.0 -> 24.5 KiB. MFM/MFV save 13327 bytes; CUDA
primal/VJP/JVP peak Torch increments 12.5/34.5/48 KiB. Flux traces are bounded at
3072 nodes: 64520/101384 bytes per FP32/FP64 trace, plus local fields; device local
storage is not counted by Torch allocator measurements. IISPH CPU saved storage
including backward graphs 974/1706 bytes (FP32/64); CUDA increments 33.5/43/34 KiB.
GMRES workspace is O(N*restart), without retaining every primal iteration.
