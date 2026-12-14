"""mDBC boundary-particle velocity conditions.

Computes ghost/boundary-particle velocities by dispatching, per boundary
material, to one of several `BCType` policies read from region config: zero,
constant (unchanged), no-slip (mirrored fluid velocity), free-slip
(tangential-only reflection), or "extended" (MLS extrapolation via
`interpolateLiuLiu`). Each non-extended policy interpolates fluid velocities
to ghost points via a Shepard-normalized SPH gather. No-ops (returns
`currentState.velocities` unchanged) when there are no boundary particles.

Both slip conditions are written on the **relative** velocity
`w = Shepard(u_fluid) - u_body` and add the wall's own velocity back
(`_ghostBodyVelocity`), so the boundary particle's normal component tracks the
wall rather than being pinned to zero:

    noSlip    u_g = u_body - w_t             (normal component = u_body . n)
    freeSlip  u_g = u_body + w_t - w_n       (published form: normal reflected)

That matters for the continuity equation, not just for advection: a wall moving
into the fluid has to enter `div(v)` with its own normal velocity, otherwise the
density change the wall drives is missing while gravity's forcing is not, and
the two diverge. diffSPH's delta-SPH does the same thing by a different route --
it restores `boundaryBodyVelocities` before `computeMomentum`
(`schemes/weaklyCompressible/deltaSPH.py:169`) instead of folding the body velocity into the BC.

Graded against the wall normal (`scripts/probe_boundaryVelocityModes.py --mode
verify`) the decomposition (normal, tangential) is now `freeSlip` **(-1, +1)**,
the published form, and `noSlip` **(0, -1)**.

**`freeSlip` reflects the fluid's normal component as of
`DELTASPH_VALIDATION_PLAN.md` 5.7.** It used to project it out (0, +1), so the
wall never opposed an approaching fluid particle and contributed half the
compression signal it should to the SPH divergence. Measured cost on Marrone
3.1: with a non-reflecting, non-slipping bed the dam-break tongue thinned to
2.8 dx and shed fliers 8 dx ahead of the front, which reached the far wall
early and drove the P1 probe to ~10x the reference; the bed also went to
*negative* pressure under the front (an attracting wall). Switching this case's
wall to free slip restored the tongue to 10-14 dx and halved the flier lead.

**`noSlip` still projects rather than reflects** ((0, -1) against the published
(-1, -1)) -- deliberately, not overlooked. `DFSPH_IMPROVEMENT_PLAN.md` Part 9's
addendum measured the reflecting form as *worse* on the bounded DFSPH case, with
or without `mdbcNoPenetrationShift`. Revisit it with that case in hand, not
blind.

The DualSPHysics scheme uses the separate mDBC2 continuity and viscosity laws.
For the generic delta-SPH closure at a stationary wall (`u_body = 0`), `noSlip` is bit-for-bit what this module
computed before; `freeSlip` is not, by design.
"""

from typing import Any
import torch
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from warpSPHCore import compileGlue
from typing import Optional, Union, Tuple
from warpSPHCore import *

__all__ = ['computeBoundaryVelocities']



from warpSPH.configurations.moduleConfigurations.boundaryConditions import BCType
from warpSPH.configurations.region import RegionType
from warpSPH.configurations.simulationConfig import SimulationConfig
from ...enumTypes import *
from ...configurations.moduleConfigurations.gravity import GravityType, gravityConfiguration
from ...configurations.weaklyCompressible import DualSPHysicsConfig, Sun2017DeltaSPHConfig, WeaklyCompressibleSPHConfig

from ..liu import interpolateLiuLiu
from ._util import stateHasBoundaryParticles
from ..boundaryConditions.mirrorVelocity import mirrorVelocity
from ...utils.syncFree import deviceConstant, ghostSourceIndex, ghostTargetIndex, scatterRows


def _shepardFluidVelocity(currentState: Any, config: SimulationConfig, adjacency: Optional[Union[AdjacencyList, CompactHashMap]]):
    """The fluid velocity gathered onto the ghost nodes and its Shepard sum,
    `(sum_j u_j W_ij V_j, sum_j W_ij V_j)`; `_slipVelocity` normalizes.

    Rows other than `kinds == 2` come back zero: the gather runs
    `FluidToGhost`, so only ghost rows accumulate.
    """
    props = OperationProperties(
        kernel = config.kernel,
        operation = WarpOperation.Interpolate,
        supportMode = SupportScheme.Gather,
        operationMode = OperationDirection.FluidToGhost,
    )
    qVel = warpOperation(
        currentState, props, domain = config.domain, adjacency = adjacency,
        queryValues = currentState.velocities,
    )
    shepValue = warpOperation(
        currentState, props, domain = config.domain, adjacency = adjacency,
        queryValues = torch.ones_like(currentState.densities),
    )
    return qVel, shepValue


def _ghostBodyVelocity(currentState: Any, schemeConfig: Any) -> torch.Tensor:
    """The wall's own rigid-body velocity, broadcast onto its ghost nodes.

    **Only particles owned by a `RigidBody` get a non-zero value; everything
    else is zero.** That restriction is the whole subtlety. The BC arithmetic
    runs on ghost rows, but a body velocity is written on the *boundary* rows
    (`rigidBody/update.py`), so this has to map across via `ghostIndices` --
    and it is tempting to just read `currentState.velocities` there. That is
    wrong: for a wall with no rigid body those rows hold whatever the last
    step's BC left behind, not a prescribed wall motion, so feeding it back in
    as `u_body` makes the condition compound on its own output. Measured:
    `scripts/probe_boundaryVelocityModes.py --mode verify` graded `freeSlip`'s
    normal slope at **-3** instead of -1, because `u_g . n = 2(u_body . n) -
    f . n` with `u_body . n` already equal to `-f . n` from the previous step.

    This term was historically dead (it read the ghost rows, which are always
    zero), which is why the compounding never showed up before it was fixed.
    """
    ghostMask = currentState.kinds == 2
    bodyVelocity = torch.zeros_like(currentState.velocities)
    bodies = getattr(currentState, 'rigidBodies', ())
    if bodies:
        owned = torch.zeros(currentState.velocities.shape[0], dtype=torch.bool,
                            device=currentState.velocities.device)
        for body in bodies:
            idx = getattr(body, 'particleIndices', None)
            if idx is not None:
                owned.index_fill_(0, idx, True)
        bodyVelocity = torch.where(owned.view(-1, 1), currentState.velocities,
                                   bodyVelocity)
    # bodyVelocity[ghostMask] = bodyVelocity[ghostIndices[ghostMask]], without
    # the mask-induced host sync (utils/syncFree.py)
    src = ghostSourceIndex(currentState.kinds, currentState.ghostIndices)
    bodyVelocity = torch.where(ghostMask.view(-1, 1), bodyVelocity[src], bodyVelocity)
    return bodyVelocity


@compileGlue
def _slipVelocity(qVelSum, shepValue, bodyVelocity, ghostOffsets, reflect: bool):
    """The ghost velocity of the slip conditions, from the Shepard gather:
    free slip (`reflect`) keeps the tangential part of the relative velocity
    and reflects its normal part, no slip reverses the tangential part and
    drops the normal part (see `freeSlip` / `noSlip`). Pure elementwise torch
    (fused by `compileGlue` when enabled)."""
    qVel = qVelSum / (shepValue.view(-1,1) + 1e-7)
    r_ib = torch.linalg.norm(ghostOffsets, dim=-1)
    n_b = ghostOffsets / (r_ib.view(-1,1) + 1e-7)
    w = qVel - bodyVelocity
    if reflect:
        return mirrorVelocity(qVel, bodyVelocity, n_b)
    w_t = w - torch.einsum('nd, nd -> n', w, n_b).view(-1,1) * n_b
    return bodyVelocity - w_t


def noSlip(currentState: Any, config: SimulationConfig, schemeConfig: WeaklyCompressibleSPHConfig, adjacency: Optional[Union[AdjacencyList, CompactHashMap]]) -> torch.Tensor:
    """
    Computes the no-slip boundary condition for ghost particles based on the velocities of fluid particles.
    """
    qVelSum, shepValue = _shepardFluidVelocity(currentState, config, adjacency)

    # No-slip on the *relative* velocity: reverse the fluid's tangential slip
    # about the wall, then add the wall's own velocity back, so the normal
    # component is `u_body . n` rather than 0. At `u_body = 0` this is
    # `-tangential(u_f)`, bit-for-bit what this function returned before.
    # The fluid's normal component stays projected out rather than reflected --
    # a separate, measured deviation; see the module docstring.
    bodyVelocity = _ghostBodyVelocity(currentState, schemeConfig)
    if isinstance(schemeConfig, Sun2017DeltaSPHConfig):
        # Sun 2017 uses the antisymmetric extension in the viscous term.
        u_g = 2 * bodyVelocity - qVelSum / (shepValue[:, None] + 1e-7)
    else:
        u_g = _slipVelocity(qVelSum, shepValue, bodyVelocity, currentState.ghostOffsets, False)

    # out[ghostIndices[ghost]] = u_g[ghost], sync-free (utils/syncFree.py)
    return scatterRows(currentState.velocities,
                       ghostTargetIndex(currentState.kinds, currentState.ghostIndices), u_g)

def usesDualMdbc2(schemeConfig):
    return isinstance(schemeConfig, DualSPHysicsConfig) and schemeConfig.mdbcDensityScheme == 'english2025'


def dualMdbc2Tangent(query, config, adjacency, direction, weightedVelocity, weight,
                        wallVelocity, offsets, kind, reference=None):
    """Viscous reference of JSphCpu::InteractionMdbc2CorrectionT2 for wet and dry slip walls."""
    props = OperationProperties(kernel=config.kernel, operation=WarpOperation.Covariance,
                                supportMode=SupportScheme.Gather, operationMode=direction)
    covariance = warpOperation(query, props, config.domain, adjacency=adjacency, referenceParticles=reference)
    # trace(C) = -sum_j V_j (x_g-x_j) dot grad W_gj, including periodic images.
    submerged = covariance.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
    mean = weightedVelocity / torch.where(weight > 0, weight, 1)[:, None]
    wetVelocity = 2 * wallVelocity - mean if kind == BCType.noSlip else mean
    source = torch.where(submerged[:, None], wetVelocity, wallVelocity)
    length = offsets.norm(dim=-1, keepdim=True)
    normal = offsets / torch.where(length > 0, length, 1)
    tangent = source - (source * normal).sum(-1, keepdim=True) * normal
    # A zero offset has no ghost stencil or plane of projection.
    return torch.where(length > 0, tangent, wallVelocity)


def _dualMdbc2ViscousVelocity(state, config, adjacency, kind):
    weightedVelocity, weight = _shepardFluidVelocity(state, config, adjacency)
    source = ghostSourceIndex(state.kinds, state.ghostIndices)
    tangent = dualMdbc2Tangent(state, config, adjacency, OperationDirection.FluidToGhost,
                               weightedVelocity, weight, state.velocities[source], state.ghostOffsets, kind)
    return scatterRows(state.velocities, ghostTargetIndex(state.kinds, state.ghostIndices), tangent)


def freeSlip(currentState: Any, config: SimulationConfig, schemeConfig: WeaklyCompressibleSPHConfig, adjacency: Optional[Union[AdjacencyList, CompactHashMap]]) -> torch.Tensor:
    """
    Computes the free-slip boundary condition for ghost particles based on the velocities of fluid particles.
    """
    qVelSum, shepValue = _shepardFluidVelocity(currentState, config, adjacency)

    # Free slip, published form, on the *relative* velocity: keep the fluid's
    # tangential share and **reflect** its normal component, then add the
    # wall's own velocity back.
    #
    #     u_g = u_body + w_t - w_n ,   w = Shepard(u_f) - u_body
    #
    # Decomposed against the wall normal that is (normal, tangential) =
    # (-1, +1), which is what `scripts/probe_boundaryVelocityModes.py --mode
    # verify` grades against. This used to *project* the normal component out
    # (`u_g = u_body + w_t`, giving (0, +1)), so the wall never opposed an
    # approaching fluid particle and contributed half the compression signal it
    # should to the SPH divergence. Measured consequence on Marrone 3.1
    # (`DELTASPH_VALIDATION_PLAN.md` 5.7): under a dragged bed the dam-break
    # tongue thinned to 2.8 dx and shed fliers 8 dx ahead of the front, which
    # slammed the far wall early and drove the P1 probe to 10x the reference.
    bodyVelocity = _ghostBodyVelocity(currentState, schemeConfig)
    u_g = _slipVelocity(qVelSum, shepValue, bodyVelocity, currentState.ghostOffsets, True)

    # out[ghostIndices[ghost]] = u_g[ghost], sync-free (utils/syncFree.py)
    return scatterRows(currentState.velocities,
                       ghostTargetIndex(currentState.kinds, currentState.ghostIndices), u_g)

def extendedVelocity(currentState: Any, config: SimulationConfig, schemeConfig: WeaklyCompressibleSPHConfig, adjacency: Optional[Union[AdjacencyList, CompactHashMap]]) -> torch.Tensor:

    uvs = [currentState.velocities[:,d] for d in range(currentState.velocities.shape[1])]

    extendedVelocities = [interpolateLiuLiu(
        currentState.positions[currentState.kinds == 2],
        referenceParticles = currentState,
        referenceQuantities = uv,
        config = config,
        neighbor_threshold = 4,
        direction = OperationDirection.FluidToGhost,
        supportScale = 1.0
    ) for uv in uvs] # res[:,0], res[:,1:], neighCounts, A_g, b, wellConditioned


    ghostMask = currentState.kinds == 2
    # Negated to match every other `ghostOffsets[ghostMask]` consumer's
    # convention (`relPos = r_b - r_g`, e.g. `mdbc/density2025.py`). This
    # function used to omit the `-` and still land on the right answer only
    # because the ghost row's sign was itself wrong (`rigidBody/update.py`'s
    # bug); now that the root cause is fixed, the negation has to be applied
    # here explicitly. See `BOUNDARY_DENSITY_PLAN.md` §9.1.
    relPos = -currentState.ghostOffsets[ghostMask]

    velocities = [currentState.velocities.new_zeros(currentState.velocities.shape[0], device = currentState.velocities.device, dtype = currentState.velocities.dtype) for uv in extendedVelocities]

    for d in range(currentState.velocities.shape[1]):
        u_interp, u_interp_grad, numNeighbors, A_g, b, wellConditioned = extendedVelocities[d]

        shepardNominator = b[:,0]
        shepardDenominator = A_g[:,0,0]
        shepardDensity = shepardNominator / shepardDenominator
        bIndices = currentState.ghostIndices[ghostMask]

        vel = velocities[d]
        vel[bIndices] = torch.where(numNeighbors > 0, shepardDensity, vel[bIndices])

        # `wellConditioned` (interpolateLiuLiu's neighbour-count-AND-determinant
        # gate, DELTASPH_VALIDATION_PLAN.md Part 3) replaces a bare
        # `numNeighbors > 9`. Also fixed: the fallback branch read
        # `vel[ghostMask]` (always zero -- ghost rows are never written here)
        # instead of `vel[bIndices]`, which discarded the Shepard value just
        # written above for every ill-conditioned/low-neighbour row.
        vel[bIndices] = torch.where(wellConditioned, (u_interp - torch.einsum('nu, nu -> n',(-relPos), u_interp_grad)), vel[bIndices])

    extendedVelocities = torch.stack(velocities, dim = -1)
    return extendedVelocities


def constantVelocity(currentState: Any, config: SimulationConfig, schemeConfig: WeaklyCompressibleSPHConfig, adjacency: Optional[Union[AdjacencyList, CompactHashMap]]) -> torch.Tensor:
    return currentState.velocities

def zeroVelocity(currentState: Any, config: SimulationConfig, schemeConfig: WeaklyCompressibleSPHConfig, adjacency: Optional[Union[AdjacencyList, CompactHashMap]]) -> torch.Tensor:
    return currentState.velocities.new_zeros(currentState.velocities.shape[0], currentState.velocities.shape[1], device = currentState.velocities.device, dtype = currentState.velocities.dtype)


CONTINUITY_WALL_KINDS = (BCType.zeros, BCType.constant, BCType.extended, BCType.freeSlip)


def _boundaryVelocityKinds(state, kinds):
    from ...systems.identity import particleBodyIDs

    wall = state.kinds == 1
    bodyIDs = particleBodyIDs(state)
    indices = torch.where(wall, bodyIDs, torch.zeros_like(bodyIDs))
    values = deviceConstant([kind.value for kind in kinds], torch.int64, state.velocities.device)
    return wall, values[indices.long()]


def noSlipWallRows(state, config):
    kinds = [region.kind for region in config.regions if region.type == RegionType.Boundary]
    wall, rowKinds = _boundaryVelocityKinds(state, kinds)
    return wall & (rowKinds == BCType.noSlip.value)


def computeBoundaryVelocities(currentState: Any, config: SimulationConfig, schemeConfig: WeaklyCompressibleSPHConfig,
                             adjacency: Optional[Union[AdjacencyList, CompactHashMap]], *, wallKinds=None, viscosity=False) -> torch.Tensor:
    """Reconstruct the selected sampled-wall modes, keeping other rows as supplied."""
    if not stateHasBoundaryParticles(currentState, config):
        return currentState.velocities
    BCTypes = [region.kind for region in config.regions if region.type == RegionType.Boundary]
    activeKinds = BCTypes if wallKinds is None else tuple(kind for kind in BCTypes if kind in wallKinds)
    # In mDBC2 the physical wall motion enters continuity. Only viscosity
    # consumes the tangential velocity reconstructed from the ghost neighbours.
    if not viscosity and usesDualMdbc2(schemeConfig):
        activeKinds = tuple(kind for kind in activeKinds if kind not in (BCType.freeSlip, BCType.noSlip))
    if not activeKinds:
        return currentState.velocities
    with record_function("[warpSPH] - (mdbc) - computeBoundaryVelocities"):
        boundaryMask, BCmask = _boundaryVelocityKinds(currentState, BCTypes)
        
        outputVelocities = currentState.velocities.clone()

        if BCType.zeros in activeKinds:
            zeroVelocities = zeroVelocity(currentState, config, schemeConfig, adjacency)
            mask = BCmask.view(-1,1) == BCType.zeros.value
            mask = mask & boundaryMask.view(-1,1)
            # print("Applying zero boundary condition to", torch.sum(mask).item(), "particles.")
            outputVelocities = torch.where(mask, zeroVelocities, outputVelocities)
        if BCType.constant in activeKinds:
            constantVelocities = constantVelocity(currentState, config, schemeConfig, adjacency)
            mask = BCmask.view(-1,1) == BCType.constant.value
            mask = mask & boundaryMask.view(-1,1)
            # print("Applying constant boundary condition to", torch.sum(mask).item(), "particles.")
            outputVelocities = torch.where(mask, constantVelocities, outputVelocities)
        if BCType.extended in activeKinds:
            extendedVelocities = extendedVelocity(currentState, config, schemeConfig, adjacency)
            mask = BCmask.view(-1,1) == BCType.extended.value
            mask = mask & boundaryMask.view(-1,1)
            # print("Applying extended boundary condition to", torch.sum(mask).item(), "particles.")
            outputVelocities = torch.where(mask, extendedVelocities, outputVelocities)        
        if BCType.noSlip in activeKinds:
            noSlipVelocities = (_dualMdbc2ViscousVelocity(currentState, config, adjacency, BCType.noSlip)
                                if usesDualMdbc2(schemeConfig) else noSlip(currentState, config, schemeConfig, adjacency))
            mask = BCmask.view(-1,1) == BCType.noSlip.value
            mask = mask & boundaryMask.view(-1,1)
            # print("Applying no-slip boundary condition to", torch.sum(mask).item(), "particles.")
            outputVelocities = torch.where(mask, noSlipVelocities, outputVelocities)            
        if BCType.freeSlip in activeKinds:
            freeSlipVelocities = (_dualMdbc2ViscousVelocity(currentState, config, adjacency, BCType.freeSlip)
                                if usesDualMdbc2(schemeConfig) else freeSlip(currentState, config, schemeConfig, adjacency))
            mask = BCmask.view(-1,1) == BCType.freeSlip.value
            mask = mask & boundaryMask.view(-1,1)
            # print("Applying free-slip boundary condition to", torch.sum(mask).item(), "particles.")
            outputVelocities = torch.where(mask, freeSlipVelocities, outputVelocities)

        return outputVelocities
            


        # qVel = warpOperation(
        #     currentState,
        #     OperationProperties(
        #         kernel = config.kernel,
        #         operation = WarpOperation.Interpolate,
        #         supportMode = SupportScheme.Gather,
        #         operationMode = OperationDirection.FluidToGhost
        #     ),
        #     domain = config.domain,
        #     adjacency = adjacency,
        #     queryValues = currentState.velocities,
        # )
        # shepValue = warpOperation(
        #     currentState,
        #     OperationProperties(
        #         kernel = config.kernel,
        #         operation = WarpOperation.Interpolate,
        #         supportMode = SupportScheme.Gather,
        #         operationMode = OperationDirection.FluidToGhost
        #     ),
        #     domain = config.domain,
        #     adjacency = adjacency,
        #     queryValues = torch.ones_like(currentState.densities),
        # )

        # qVel = qVel / (shepValue.view(-1,1) + 1e-7)

        # bodyVelocity = currentState.velocities

        # bIndices = currentState.ghostIndices[currentState.kinds == 2]

        # u_g = 2 * bodyVelocity - qVel

        # r_ib = torch.linalg.norm(currentState.ghostOffsets, dim = -1)
        # n_b = currentState.ghostOffsets / (r_ib.view(-1,1) + 1e-7)

        # projected_vels = u_g - torch.einsum('nd, nd -> n', u_g, n_b).view(-1,1) * n_b

        # boundaryVelocities = currentState.velocities.clone()
        # boundaryVelocities[bIndices] = u_g[ghostMask]

        # projectedVelocities = currentState.velocities.clone()
        # projectedVelocities[bIndices] = projected_vels[ghostMask]

        # return boundaryVelocities, projectedVelocities
