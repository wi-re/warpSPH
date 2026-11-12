# Native solver layouts and graph integration

## Application boundary and integrator contract

`NativeMortonLayout` prepares the complete next system/configuration between
accepted steps. Initial adoption sorts the state; later adoptions happen only
when its current Verlet list is stale and the Morton permutation changes. Every
native stage sees its actual input order. Native search may rebuild a list within
a step without changing the order. The adapter drops old search and row caches
when adopting a layout, so indices never refer to a different row basis.

The existing explicit/map integrator and native finalization run unchanged.
ACSPH remains one exact outer Euler map around its internal pseudo-time solve;
its six position/velocity history fields and previous dt travel with the system.
DFSPH retains all three physical pressure/impulse warm-start fields. Delta-SPH
surface-mask memory and lazy diagnostic particle axes are declared explicitly.

CompSPH/CRKSPH graph requests use this same accepted-boundary route for one-step
explicit methods. Their existing eager `MortonStepper` route continues to carry
UID-mapped multistep history, implicit seeds and FD-JFNK continuation. An implicit
or multistep request cannot silently enter the native graph route. Particle-valued
tolerances, arbitrary solver contexts, exact JVP and implicit differentiation
remain guarded until their respective adapters are qualified.

## Bodies, inputs and observations

Ghosts receive fresh nonnegative UIDs in Morton runner initialization. Legacy
input-order initialization keeps its old UID convention. Reordering conjugates
the reciprocal ghost/boundary relation. Rigid-body geometry retains compact local
order; global body and ghost scatter rows are joined by persistent UID. Empty
analytic body rosters may use the boundary library's int64 label type alongside
int32 fluid labels.

Analytic providers retain their pointwise geometry and rebind owned body objects.
The standard analytic boundary provider, declared UID-valued callbacks, planes,
all-particle regions and pinned-band geometry are admitted. Arbitrary stateful
callbacks or custom providers require an explicit adapter. Four kinematic body
steps through repeated permutations, analytic distance permutation and finite /
unbounded analytic body pose restarts have regression fixtures. These are adapter
checks, not new moving-wall physics validation.

Particle frames and native stage states/derivatives export in ascending UID
order. Stage CSR rows, columns and build anchors follow that state. Trajectory
headers also rebind body scatter rows, preserve fractional ghost offsets and
declare particle/global axes. The native delta-SPH bundle now names the actual
weakly compressible update type, fixing its stage-import mismatch. ACSPH's named
dynamic position tensors import separately from constructor fields.

## Numerical restart memory

The atomic `nativeMemory` group adds ACSPH BDF history (incremental and absolute
position variants), previous/next dt, delta surface masks, rigid-body poses and
loads, and the adaptive pseudo-time convergence schedule. The last item matters:
ACSPH's remembered first-converged iteration determines subsequent host stopping
checks. Losing it changed the next accepted pressure even with identical particle
and BDF fields; preserving it restores continuation.

The spatial seed explicitly labels compute-order UIDs and numeric list-build
positions/supports. Restart reconstructs the previous list generation from these
anchors, without serializing CSR, pointers, graph objects or executable search
caches. Physical state and history remain UID ordered. Static numerical settings,
body-local geometry and supported analytic representations are fingerprinted;
callbacks/geometry are reconstructed from the same configured case. Infinite
mass/inertia of an unbounded static analytic wall are admitted only as those
declared constants. Particle, pose and numerical history values must be finite.

## CUDA graph behavior

Adoption invalidates captured row addresses, clears the private RHS graph and
forces warm-up/validation before recapture. Stable layouts retain replay. Native
fixed host dt inputs become device scalar inputs to the existing whole-step
wrapper. Pipelined outputs retain the preceding step's config/body view while
the next step uses its newly adopted layout.

A host boundary-kind read in the viscosity reference helper prevented capture,
including on a fluid-only case. It now uses the existing layout-scoped boundary
flag and cached ghost rows. This preserves the calculation and removes repeated
host reads. Existing graph eligibility restrictions still apply; storing full
stages continues to use eager whole steps, while ACSPH can retain iteration graphs.

Retained validity flags share the runner's existing readback. Whole-step graphs
capture the read-only final-envelope observation **after** the numerical step;
its flag travels through the existing deferred-decision packet. A stale endpoint
requests preparation of the next attempt, rather than rejecting the completed
step. Post-step position/support changes invalidate that observation and compute
a fresh flag. Native transitions preserve declared constant UID buffers; later
hook writes/replacements undergo a value check. Both mutation paths have tests.
Liu interpolation now uses a private support view instead of replacing the
physical state's support tensor during observation, preserving cache ownership.

The forced-resort graph fixture records **two captures, fourteen replays and zero
fallbacks**, both sequentially and with pipelined output. Graph/eager particle
results are bitwise equal when evaluated in the same adopted layout. Sampled
walls retain replay and reciprocal ghost relations. CompSPH and CRKSPH each
record one capture and eleven replays in the short runner fixture.
