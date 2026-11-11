# Active polygon contact, body loads and delta-SPH restart

11 November 2026. Continuation of the [first polygon AD slice](native_analytic_boundary_ad_2026_11_11.md)
on the same canonical `codex/analytic-boundary-ad` branches. Core, integrators and
boundary implementation sources are unchanged in this follow-up. No commit,
merge, push, historical-worktree edit or Focus change was made.

## Implementation and actual coverage

`tests/test_nativeAnalyticImpactAD.py` exercises the production delta-SPH
symplectic-Euler step with two fresh RHS evaluations, default detector/shifting,
hydrostatic/mirror closures and once-per-step contact finalization. The nx8
fixture uses dt=1e-4, gravity disabled, weakly compressed asymmetric fluid,
initial velocity (0.07, -2), and a tilted polygon tank. The bottom fluid row starts
0.4 dx closer to the wall. Prescribed and dynamic bodies start with velocity
(0.03, 0.02), angular velocity 0.1 and angle 0.013; dynamic mass/inertia are 2/0.5.
These are declared physical test inputs, not solver/model changes. Three particles
receive a nonzero production impulse in the two-step product window; pressure and
viscous force and torque are nonzero.

Nine live controls cover rigid translation, angle, fluid query positions, state
supports, wall vertices and body linear/angular velocity. Tests include each
control independently and a combined direction, output fluid state, body state,
per-step booked loads and actual impulses, bitwise live/non-live/forward primals,
and weighted VJP/JVP transpose products. Contact masks must agree across every
numerical perturbation. Exact ties, vertex hits and branch/topology-change
sensitivities remain outside the derivative contract.

The reaction check uses the actual per-body pressure/viscous stage accelerations:
body force is minus fluid momentum rate, and body torque plus the centre-to-origin
lever balances fluid angular-momentum rate about the world origin. Dynamic
velocity and pose updates are checked against the existing load-driven update.
The existing model explicitly excludes the velocity contact impulse from booked
body loads. No total coupled momentum/energy or physical inverse-design claim
follows from these pressure/viscous identities. No force, filter, coefficient,
closure, tolerance, precision guard or stage schedule was changed. Formulas remain
those in `analyticBoundary/noPenetration.py`, `wallTerms.py`, `stages.py` and
`rigidBody/stages.py`; the rigid integrator's stale docstring was corrected.

The active fixture exposed a real default input-order restart defect: the runner
loaded particle fields but reset moving bodies to their sampled initial state.
The audited native delta-SPH analytic route now saves and reads the existing
`nativeMemory` checkpoint group in input order as well as Morton order. It
preserves body pose/velocity/load, numerical histories/masks, timestep and retained
list build envelope. UID-sorted histories/masks are mapped back to loaded storage
order before list adoption. Exported input-order particle fields retain their
storage order. Other ordinary input-order schemes keep their previous export
behavior. Nonzero-time legacy native analytic particle-only checkpoints now fail
explicitly instead of silently resetting body state; no reconstruction of missing
memory is inferred.

Four steps versus complete 2+2 runner restart are bitwise identical for all
particle tensors, histories, body state and loads in both input and Morton order.
The input-order fixture reverses initial UID storage to exercise axis restoration.
It also verifies explicit rejection after removing required numerical memory.

## Numerical evidence and limits

[Evidence](../../warpSPHDevelopment/core/experiments/analytic-boundary-ad/2026-11-11-impact-r1/)
and [retained probes](../../warpSPHDevelopment/core/research/native-backend/experiments/analytic_impact_ad_20261111/)
include pinned sources/settings, earlier failed controls, common-input fields,
raw logs, wheel/library hashes and build observations. The earlier sealed first
slice remains unchanged.

| Gate | Final result |
|---|---|
| Five active-impact/reaction/restart tests, CPU | Pass in FP32 and FP64 |
| Same five tests, CUDA | Pass in FP32 and FP64; source-qualified focused frontend library |
| Earlier three trajectory/restart/cache tests | Pass on CPU/CUDA in both precisions with checkpoint repair |
| Existing particle-order/numerical-memory regression | 26 pass, CPU FP64; Core Warp/native frontend configuration |
| Four-wheel isolated installation, Warp package and metadata absent | 20 pass, 1 CUDA skip in each precision; final frontend r7 wheel |

FP64 directional differences use step 3e-4 and the original 3e-7 relative /
3e-9 absolute budget. A retained five-step sweep shows rounding growth in small
load derivatives below that step; all controls pass at 3e-4. FP32 transpose
products pass at the earlier unchanged budget. **Direct FP32 trajectory differences
remain unresolved:** the 1e-2 screen fails, and a five-step-size sweep from 0.003
to 0.3 does not find a common passing step. Masks remain identical. These failures
are retained, not converted to passes or hidden by widening budgets.

The maintained FP32 numerical check instead starts an independent all-FP64
process from the exact rounded FP32 initial particle/body fields, nominal support
and controls. All nine controls and the combined FP32 JVP agree with independent
all-FP64 central differences at the unchanged 4e-3 relative / 4e-5 absolute FP32
budget. This is an explicit common-input cross-precision check, not qualification
of direct FP32 differences or a proof that all remaining discrepancy is rounding.
Only sampling inputs are frozen; the live controls enter afterward and remain
attached through the actual step. The reference process is CPU FP64 even for
CUDA FP32 screens, with its precision/device/cache settings explicit.

The first attempted fixture used approach speed -0.3: pressure turned particles
outward before finalization, so no actual impulse acted. Its failed activation
assertion and exact source are retained. The increased prescribed approach speed
makes the existing impulse act; no contact law was altered. A broader regression
attempt with Core native and legacy fixture-default Warp neighbour selection was
rejected by the existing backend guard; its log is retained. The 26-test regression
was then run in its compatible Core-Warp/native-frontend configuration. Pure native
and physical no-Warp gates above are separate.

All runs here are repeated tiny 2/4-step numerical controls, intentionally without
video/viewer registration. They stream step/time/contact counts/cost and CUDA
runs use 600-second watchdogs. No substantial physical trajectory or overnight
allocation was launched. CUDA jobs were serial. Correctness timings are not
throughput comparisons. Whole moving-body CUDA graph capture, long objectives,
physical work/energy closure, alternate wall pressure/viscosity models, round or
conditioned geometry and other schemes remain unqualified by this follow-up.

## Build cost

No compiled operator changed, so the CUDA controls reuse the source-qualified
complete Core and focused frontend libraries from the first slice. Digests,
actual dispatch and library hashes are recorded again. This does not complete the
stopped broad frontend CUDA build.

Three isolated warm CPU processes imported the native stack and loaded Core,
frontend and edge/fixed/wall/contact libraries in 0.753–0.792 seconds. The library
load portions totalled 0.0580–0.0613 seconds; repeated in-process cache hits were
microseconds. Core/frontend Ninja dry runs reported no work. This measures warm
source/JIT caches, not cold compilation or installed-prebuilt startup. The broad
cold CUDA cost and per-file compiler timings remain in the first slice's evidence.

The private normal offline frontend wheel refresh verified byte identity of 217
native source/header files and restored their old timestamps after pip reinstall,
avoiding a timestamp-induced rebuild. Wheel payloads, installed module origins,
Warp absence and `pip check` are independently verified. This recipe is retained
research, not a maintained pip/build policy or a cold-build speedup claim. Next
build work must isolate cold/incremental/header invalidation and per-family
compiler/template cost before changing library loading.

## Next dependency

Qualify existing IISPH then DFSPH pressure/BC variants individually, beginning
with declared static/fixed-support scope and retaining their solve/convergence,
rebuild, replay and restart contracts. The direct FP32 difference limit stays open.
ACSPH follows existing consumers and retains the restored particle-wall
source-count/history control. Compressible support/EOS/momentum/energy closures,
closed gas, planar reflection and piston work precede curved shocks.
