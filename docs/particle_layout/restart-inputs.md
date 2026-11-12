# Restart and numerical inputs

## Restart contract

Morton state exports now carry a versioned `integration` group. It records the
method, a portable numerical-configuration digest, last/next timesteps, complete
UID-ordered derivative history, BDF state snapshots and admitted method-owned
memory. An eligible FSAL prior stores the raw endpoint derivative rather than
the finalizer's step-average diagnostic. No search list, edge cache, process
pointer or executable callback is stored in this group. Existing configuration
serialization is separate and unchanged.

Writes use a sibling temporary file and atomic replacement. A failed write
preserves the preceding checkpoint. Reads validate the method, configuration,
frame time, roster, precision, schemas, history capacity, snapshots and context
axes before returning memory. Search resources are rebuilt from the restored
physical state. Nonzero-time multistep state-only restarts are rejected rather
than silently repeating a bootstrap. The input-order runner keeps its existing
state-only format and behavior.

Direct callers can pass `continuation=Continuation(state, history, prior_step)`,
`integrator=method`, `config=config`, `schemeConfig=scheme_config`, `last_dt=dt`
and `next_dt=next_dt` to `exportSimulationSystem`. Restore the physical frame
with `restoreCheckpoint`, then use `readContinuation` on its integration group.
The Morton runner does this automatically. A physical post-step hook restarts
history; observations do not.

## Additional numerical inputs

Alongside the existing fixed-step AB/ABM/AM/BDF and RK tableaus, `MortonStepper`
admits the library's `VariableAdams`, `AdaptiveAdams`, `NDF` and `AdaptiveNDF`
objects. Their contexts declare integrated field blocks explicitly; UID joins
transform flattened current vectors, NDF difference rows and Adams order
defects. Leading difference rows and coupled stage blocks are independent axes.
The method-owned context carries `particle_uids` at the simulator boundary.
It is portable through the same numerical checkpoint format.

`as_scheme()` also handles these non-tableau method objects for generic
`runtime.solve`. Acceptance transforms numerical continuation while retaining
callback/result stage observations in their evaluated order. NDF quadrature's
known state is an explicitly UID-bearing observation. NDF remains restricted to
fluid-only evolution without boundary projections and with compatible energy
disabled; those restrictions preserve its existing finalize requirements.

DIRK methods with an implicit first stage accept one UID-bearing `warmStart`
stage; coupled methods accept one per stage. Seeds are remapped into the entire
attempt's compute order, including after a coverage retry. They change guesses,
not equations. Raw arbitrary preconditioners remain rejected. Wrap a pure
preconditioner as `UIDPreconditioner(ids, action)` to declare its input basis.
The action receives its vectors and physical system states in that order;
coupled systems preserve stage-major blocks. The live evaluation/resource token
is separately exposed as `compute_evaluation_context`, retaining its real owner.
Unlabelled tensor-valued preconditioner contexts and particle-valued tolerances
remain unadmitted.

## Boundaries, forcing and ghosts

Morton keys now wrap periodic axes and clamp nonperiodic axes. Stable ties keep
incoming order. CompSPH/CRKSPH admit solid wall rows as well as fluid rows. Fixed
wall volumes travel in the explicit particle field `wallVolumes`, preserving
their initial physical meaning through sorting, list rebuilds and checkpoint
restart. A native cache also records its UID owner so entering the spatial path
after an independent row change joins the correct volumes. A bare legacy cache
without that owner requires explicit `state.wallVolumes`. The ordinary path
still uses its previous config cache when that optional state field is absent.

The native boundary dispatcher accepts explicit pure adapters:

```python
from warpSPH.evaluation import UIDValues, AllParticles, PlaneRegion

force = UIDValues(state.UIDs, particle_forces)
bc = BoundaryCondition(BoundaryConditionType.forcing, AllParticles(),
                       forcingFunctions=[force])
scheme_config.boundaryConditions = [bc]
```

`UIDValues` owns constant per-particle values; native force units are preserved.
`AllParticles` and `PlaneRegion` declare pointwise geometry. Velocity/internal
energy Dirichlet values and declared update fields are also supported. Geometry,
rosters, target shapes and precision are checked before sorting. These adapters
do not infer a row axis from tensor length. Boundary projections and forcing
disable FSAL reuse. Opaque closures, time-advancing sources and `sourceTerms`
transactions still require separate adapters. The global two-entry work/heat
vector `sourceEnergyRates` is now explicitly global, including when N equals two.

`permute_boundary_state` declares complete row/global/index schemas for WCSPH,
incompressible, DFSPH and ACSPH particle states. It gathers row values and
conjugates the reciprocal ghost/boundary map, preserving -1 sentinels. Body-local
geometry retains its compact order; global scatter rows are rebuilt by particle
and ghost UIDs. `reorder_boundary_system` returns a matching next system,
private config with cleared row caches, and adapted body config for the native
one-step WCSPH route. The caller commits all three after acceptance. It discards
search/diffusion caches and retains explicitly permuted surface-mask history.
Opaque boundary callbacks and analytic providers are rejected. It does not adapt another family's system history, a CUDA
graph or a retained multistep history.

Ghost construction has an explicit `persistent_ids=True` option. It allocates
fresh nonnegative IDs from the counter and advances it, avoiding the legacy
`-boundaryUID` collision at zero. The default constructor retains its legacy
identity behavior. Existing negative-ID ghost states must be resampled with
that option before using the new UID layout utilities. Automatic runner Morton
stepping remains limited to CompSPH/CRKSPH; WCSPH ghost/body adaptation is an
explicit accepted-boundary utility. It does not enable UID trajectory/checkpoint
export for those other state families; callers must handle their observation
order explicitly before adopting it in a trajectory-producing application.

## Deferred population infrastructure

Implement accepted-boundary population events for the fluid CompSPH/CRKSPH
route first. A step attempt keeps a fixed dimension and roster, including every
JFNK probe and rejected attempt. After acceptance, one event transaction creates
and removes all declared fields, allocates fresh UIDs, updates relations and
invalidates search resources. Initially restart multistep/FSAL memory after a
population change. Introduce variable-roster output frames with explicit IDs
and event provenance. These provide storage/lifecycle infrastructure for future
features; physical inlet/outlet conditions remain separate work. Preserve the
existing fixed-roster format and input-order default.
