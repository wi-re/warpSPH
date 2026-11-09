# Native meshless and solve AD follow-up

This work follows the completed native port; its evidence gates remain separate.
The user Focus line and the original checkouts are unchanged. Paired isolated
branches start at frontend23de8c7c / Core c2b8aaf. Nothing is merged or pushed.

## Actual meshless execution and supported derivative

The production route is ConservedLagrangian stage lifecycle -> frontend
prepareStage -> native Meshless.build -> StepContext.rates -> frontend
computeRates -> Core PreparedLauncher -> moments, gradients, limiter and flux.
The historical exact-delta adapter is not this route. Native VJP/JVP now covers
continuous positions, supports, periodic domain bounds, number volumes, moment
inverse/conditioning, reconstruction, selected limiter, material gamma, prescribed
timestep, MFM/MFV fluxes, conserved updates and the package-owned Hancock,
SSPRK and KDK compositions. Native fused primal arithmetic is preserved.

Initial scope: closure=none, full-rank geometry, one population, fixed CSR,
orders1/2, W2/W4/W6/cubic/quintic/B7. MFM has exactly zero mass rate;
MFV mass exchange and its active mass cap are differentiated separately.
Projected closure, deficient-rank geometry, chunks/distributed execution,
automatic timestep selection and other kernels explicitly reject AD.

CSR membership, support admission and periodic winding are fixed discrete
choices; positions/supports/domain lengths remain continuous. Extrema use the
literal last selected sample on ties, and scalar min/max select their second
operand on equality. Reconstruction, fallback, caps, positivity, pressure floors
and retry choices use their selected primal branch. A retry differentiates its
selected arithmetic, not the discrete decision. Timestep is externally supplied;
there is no derivative through automatic selection. These are first-order products.
Public rank checking is eager; a separately prepared full-rank chain supports
capture subject to its own CUDA qualification.

Expanded fallback tests found a missing1/h in the radial-g derivative. The
original complete library fails four independent forced-fallback checks; the
repaired CPU library passes. Retry finite differences use distinct sound speeds;
an independent tie equation separately checks second-operand selection.

## CPU qualification checkpoint

Core b2aef22:135 pass /4 CUDA graph skips with both dtypes, three dimensions,
six kernels, independent Torch equations, numerical reverse/forward checks,
weighted products, conservation, branch controls and input/topology lifetime.
Frontend consumers113 pass /3 skips per configured precision; actual AD owners10
per precision include stage preparation, tensor gamma/timestep and temporal maps.
All288 sampled primal tensors are bitwise equal to the merged baseline.
Separate expanded source-import gate135 pass /4 skip, Warp-launch rejection65
FP32 /69 FP64, and actual isolated installed-without-Warp gate135 pass /4 skip.
Installed wheels predate the CUDA-only stream fix and equivalent parentheses
cleanup; final source CPU build was repeated after those changes.

Final complete Core CPU cache /tmp/native-ad-a2-full-cache-cpu-r4;
source hashes /tmp/native-ad-a2-full-cpu-sources-r4.json. Frontend library
0a12e9bd1d7d74799e5dd79b2fcfa3f27b2aff8bd6b50bedac61e6c249faae62
has no dependency on the changed MFM AD header (Ninja dependency audit).
Immutable verified receipt: frontend-native-meshless-solve-ad-20261109/a2-cpu-r1
under the external development experiments root. Earlier receipts are unchanged.

N27,D3,FP32 full geometry+order2: MFM primal.428ms,VJP3.683ms,JVP2.772ms;
MFV .440/3.887/2.833ms. Saved unique tensor storage13327 bytes each. Pair traces
are bounded (3072 nodes for flux), with Float32/Float64 trace storage64520/101384
bytes plus local fields. These are local overhead measurements, not tuning.

## CUDA status

Full A1 owners and delayed scalar-capture regressions passed both precisions in
the first complete build. Initial MFM CUDA tests exposed a new product launcher
using the default stream instead of Torch's current stream. The repaired source
uses the current stream and device guard. New full Core CUDA build/qualification
is active under the shared lock; no claim of repaired CUDA/graph qualification.
A sandboxed build attempt could not access the GPU; driver health was verified
outside the sandbox. It is not a hardware blocker. No peer process was stopped.

## Solve foundation

Implementation is in progress in a separate increment. ResidualActions supplies
state/parameter JVP/VJP and a real transpose action; implicitSolve independently
checks primal, tangent and adjoint residuals, rejects budget/unconverged solves,
and accepts separate transpose solve/preconditioner callbacks. fixedIterations
retains finite-algorithm and warm-start derivatives. A separate opt-in native
IISPH residual solve is being checked against independent dense pressure
equations and short composed steps. Production Jacobi/clamping is unchanged.

## Solve CPU increment

Core8c65553 exports AdjointOptions/Report, ResidualActions, implicitSolve and
fixedIterations. Nine CPU tests pass with one CUDA-only capture skip. A separate
opt-in `modules.iisph.adjoint.solveIISPHImplicit` solves the real native C F(q)
operator with prescribed Dirichlet pressure coordinates. It differentiates
positions, supports, domain lengths, masses/densities, predicted velocity,
timestep, rest density, supplied wall gradient/acceleration and pressure data.
Independent dense gather-kernel equations, numerical directions, weighted
VJP/JVP and three composed position/velocity/density-history steps pass in both
precisions. A smooth fixture deliberately avoids exact half-box contacts;
periodic contact conventions are separately owned by the established kernel tests.
No production Jacobi, pressure clamp or timestep default changed. Closed periodic
singular pressure systems are not silently pinned by this opt-in API.

Distinct current CPU source import, source launch and real installed-without-Warp
gates each pass31 checks with one CUDA capture skip per configured precision.
Normal offline wheel installation, pip check, isolated interpreter, module-origin
checks and fresh native source JIT were used. Installed native library hashes:
Core05c373e70d4b2dbab8235cf5a5c685aa617f10c3a82118cd799bee691c4bb9fc;
frontend2766f8083a95f6449e15caf871023606dc6a552a332219fdf2ac5db895e08079.
Verified immutable external receipt a3-cpu-r1 contains exact packaged source,
maintained code/tests, raw checks and native libraries. It does not claim CUDA.

For the five-particle real pressure solve, CPU FP32 primal/VJP/JVP medians are
3.116/7.262/10.501ms; FP64 3.184/6.989/10.214ms. Unique saved tensor storage
including the backward linearization graphs is974/1706 bytes respectively.
The residual actions cache a state reverse graph and use O(N*restart) GMRES
workspace; they do not store the whole primal iteration history.

Updated A1 CPU overhead (same small ordinary FP32 fixture): baseline primal/
VJP/JVP .0703/.3593/.3003ms; refined .0758/.4667/.3834ms. VJP/JVP overhead is
about30%/28%, with unchanged saved tensor storage1850 bytes. The initial17%/21%
receipt predates the final wide accumulation and is superseded for this comparison.

The isolated coupled BDF feasibility control passes VJP/JVP in both precisions.
See [the ACSPH integration path](native_acsph_ad_integration_path_2026_11_09.md)
for physical residual blocks, histories, incremental precision, gauge/contact,
wall closure and surface-flag requirements. Its spatial stand-in does not qualify
production ACSPH spatial kernels or the epsilonV-only stop test.

CUDA qualification exposed further meshless product differences after the stream
repair and a legacy Warp-only test being run under a global native frontend
setting. The latter now explicitly selects its owner. Scalar native gamma
construction is made capturable and gets a separate native graph regression.
Remaining differential differences are under per-input diagnosis; tolerances
are unchanged. The Core frozen test harness also omitted its pytest project
configuration; current owner paths are being rerun with the proper configuration.
