"""Weakly-compressible state and lifecycle adapter.

The integrators package owns RK/Verlet arithmetic. Modules own stage memory,
post-step shifting/contact physics, body advancement and lazy diagnostics.
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional
import copy
import torch
from warpSPHCore import *
from warpSPHIntegrators.state import BaseIntegrationSystem, ComponentUpdateSpec, PositionUpdateSpec, constant, get_reference_state, integrated, reference_state, tagged
from warpSPHIntegrators.schemes import IntegrationSchemeType
from warpSPHIntegrators.state.fields import update_component, update_position
from .identity import ParticleIdentityState
from ..modules.mdbc.corrections import noPenShift, applyNoPenetration, _meanBoundaryNormal
from ..modules.shifting.transport import shiftTransport
from ..modules.diagnostics.weaklyCompressible import _LazyStepDiagnostics, _statBlock, _accelStatBlocks
from ..rigidBody.update import placeBodyParticles, setBodyAccelerations, updateBodyPoses, updateBodyVelocities

if TYPE_CHECKING:
    from warpSPHBoundaries.fluxbridge import BoundaryAdjacency

__all__ = ['WeaklyCompressibleState', 'WeaklyCompressibleSystemUpdate', 'WeaklyCompressibleSystem']
# Existing unvalidated ceiling option stays disabled; no model promotion here.
_RESTORE_GRAVITY_ON_CEILING_NOPEN = False


@dataclass
class WeaklyCompressibleState(ParticleIdentityState):
    positions : torch.Tensor = integrated('dxdt', tags=('position',))
    velocities: torch.Tensor = integrated('dvdt', tags=('velocity',))
    supports : torch.Tensor = constant(tags=('particle_support',))
    masses : torch.Tensor = constant(tags=('particle_mass',))
    # A drift field (warpSPHIntegrators/drift.py): the continuity rate's
    # velocity-linear part (`-rho div v`, reported as `drhodt_kin`) is advanced
    # with the drifts, like the positions, under the Verlet-family integrators when
    # `schemeConfig.timeCentredContinuity` is on (CEILING_STICKING_PLAN.md §3, §6).
    densities : torch.Tensor = integrated('drhodt', tags=('density',), drift_key='drhodt_kin')

    kinds : torch.Tensor = constant(tags=('particle_kind',))
    materials : torch.Tensor = constant(tags=('particle_material',))
    UIDs : torch.Tensor = constant(tags=('particle_UID',))
    UIDcounter : int = constant(tags=('particle_UIDcounter',))

    pressures : torch.Tensor = constant(tags=('damping',), default=None)
    soundspeeds : torch.Tensor = constant(tags=('soundSpeed',), default=None)
    surfaceIndicators : torch.Tensor = constant(tags=('surfaceIndicator',), default=None)
    surfaceNormals : torch.Tensor = constant(tags=('surfaceNormal',), default=None)
    surfaceLambdas : torch.Tensor = constant(tags=('surfaceLambda',), default=None)

    ghostIndices : torch.Tensor = constant(tags=('ghostIndices',), default=None)
    ghostOffsets : torch.Tensor = constant(tags=('ghostOffsets',), default=None)

    # Per-particle rigid-body acceleration at boundary/ghost rows (zero
    # elsewhere), written by `rigidBody/update.py`'s `placeBodyParticles`
    # every step. `None` until at least one rigid body has been updated once
    # (readers must treat `None` as "zero everywhere", the same fallback this
    # field replaces -- `modules/mdbc/english2025.py`'s `a_b` used to be
    # hardcoded to zero because no such field existed at all;
    # WCSPH_DEFAULT_CLOSEOUT_PLAN.md item D).
    boundaryAccelerations : torch.Tensor = constant(tags=('boundaryAcceleration',), default=None)

    # Rigid bodies: static descriptions in roster order, and their integrated
    # (B, 3) pose (x, y, theta) and velocity (v_x, v_y, omega) (rigidBody/update.py).
    rigidBodies: tuple = constant(default=(), tags=('rigid_bodies',))
    bodyPoses: Optional[torch.Tensor] = integrated('dBodyPoses', tags=('body_pose',), default=None)
    bodyVelocities: Optional[torch.Tensor] = integrated('dBodyVelocities', tags=('body_velocity',), default=None)
    # The (B, 3) acceleration (a_x, a_y, alpha) of each body at the stage,
    # set before its wall rows are placed (rigidBody/update.py).
    bodyAccelerations: Optional[torch.Tensor] = constant(tags=('body_acceleration',), default=None)
    # Row ownership of the roster's sampled walls (`rigidBody.withRoster`).
    sampledWallRows: object = constant(tags=('sampled_wall_rows',), default=None)

@dataclass
class WeaklyCompressibleSystemUpdate:
    dxdt: torch.Tensor = tagged(tags=('position_derivative',))
    dvdt: torch.Tensor = tagged(tags=('velocity_derivative',))
    drhodt: torch.Tensor = tagged(tags=('density_derivative',))
    passive: Optional[torch.Tensor] = tagged(tags=('passive_derivative',), default=None)
    #: the continuity part of `drhodt` (`-rho div v`, wall pairs included), the
    #: density's velocity-linear rate; None from schemes that do not report it
    drhodt_kin: Optional[torch.Tensor] = tagged(default=None)
    dBodyPoses: Optional[torch.Tensor] = tagged(tags=('body_pose_derivative',), default=None)
    dBodyVelocities: Optional[torch.Tensor] = tagged(tags=('body_velocity_derivative',), default=None)
    predictorWallDensity: Optional[torch.Tensor] = tagged(default=None)


@dataclass
class WeaklyCompressibleSystem(BaseIntegrationSystem):
    state: WeaklyCompressibleState = reference_state(tags=('physics_state',))
    adjacency: Optional[AdjacencyList] = None
    domain: Optional[DomainDescription] = None
    t: float = 0.0
    deltaStages: object = None
    predictedWallDensity: bool = False
    canonicalExport: bool = False
    #: particle-to-element lists of the state's non-particle bodies, carried
    #: like `adjacency` (rigidBody/elements.py)
    boundaryAdjacency: Optional['BoundaryAdjacency'] = None
    #: projected element-wall shift, in length units
    elementWallShift: Optional[torch.Tensor] = None
    #: element-wall impulse, in velocity units
    elementWallImpulse: Optional[torch.Tensor] = None

    def graphKey(self):
        if self.boundaryAdjacency is None:
            return None
        from ..rigidBody.elements import boundaryGraphKey
        return boundaryGraphKey(self.boundaryAdjacency, self.domain)

    def initialize(self, dt, *args, **kwargs):
        scheme = kwargs.get('schemeConfig')
        if any(getattr(scheme, name, False) for name in ('freezeDiffusionAcrossStages', 'freezeSurfaceMaskAcrossStages', 'surfaceMaskDiagnostics')):
            from ..modules.deltaSPH.stages import DeltaStages
            previous = self.deltaStages.surfaceStart if self.deltaStages is not None else None
            self.deltaStages = DeltaStages(previousSurfaceStart=previous)
        else:
            self.deltaStages = None
        return super().initialize(dt, *args, **kwargs)

    def initializeNewState(self, *args, verbose=False, **kwargs):
        state = get_reference_state(self)
        if verbose:   # self.t may be a device tensor: format it only when printing
            print(f'Initializing new state [t={self.t}]')
        return WeaklyCompressibleSystem(state=state.initializeNewState(), adjacency=self.adjacency, t=self.t, domain=self.domain, deltaStages=self.deltaStages, canonicalExport=self.canonicalExport, boundaryAdjacency=self.boundaryAdjacency)

    def apply_position_update(self, update, spec: PositionUpdateSpec, **kwargs):
        update_position(self, update, spec, 'position', 'position_derivative', 'velocity', 'velocity_derivative')
        updateBodyPoses(self, update, spec)
        return self

    def apply_velocity_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        update_component(self, update, spec, 'velocity', 'velocity_derivative')
        updateBodyVelocities(self, update, spec)
        return self

    def apply_quantity_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        return update_component(self, update, spec, 'density', 'density_derivative')

    def apply_state_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        # Note: DO NOT advance self.t here. Time is managed by the integrator.
        position_spec = PositionUpdateSpec(derivative_dt=spec.derivative_dt, blend=spec.blend)
        self.apply_position_update(update, position_spec, **kwargs)
        self.apply_velocity_update(update, spec, **kwargs)
        self.apply_quantity_update(update, spec, **kwargs)
        fitted = getattr(update, 'predictorWallDensity', None)
        if fitted is not None:
            from ..utils.syncFree import cachedKindIndex
            walls = cachedKindIndex(self.state.kinds, 1, kwargs['config'])
            midpoint = fitted + spec.derivative_dt * update.drhodt.index_select(0, walls)
            self.state.densities = self.state.densities.index_copy(
                0, walls, midpoint.clamp_min(kwargs['schemeConfig'].fluid.restDensity))
            self.predictedWallDensity = True
        return self
    
    def drift_fields_enabled(self, schemeConfig=None, config=None, **kwargs):
        """The midpoint method uses its stage velocity unless drift centring is requested."""
        setting = getattr(schemeConfig, 'timeCentredContinuity', False)
        if setting is None:
            return config.integrationScheme != IntegrationSchemeType.symplecticEuler
        return setting

    def drift_rates(self, velocities, aux=None, config=None, schemeConfig=None, **kwargs):
        """The continuity rate `-rho div v` at this system's configuration with the
        fluid moving at `velocities`, using the RHS's wall velocity convention.
        Evaluated on a shallow copy with the stage adjacency when available.
        """
        from ..configurations.weaklyCompressible import Sun2017DeltaSPHConfig
        from ..modules.mdbc.velocity import CONTINUITY_WALL_KINDS, computeBoundaryVelocities
        from ..modules.momentum.inconsistent import computeMomentum
        adjacency = aux[0] if aux else self.adjacency
        state = copy.copy(self.state)
        fluid = (state.kinds == 0).unsqueeze(-1)
        state.velocities = torch.where(fluid, velocities, state.velocities)
        if not isinstance(schemeConfig, Sun2017DeltaSPHConfig):
            state.velocities = computeBoundaryVelocities(state, config, schemeConfig, adjacency,
                                                         wallKinds=CONTINUITY_WALL_KINDS)
        from ..rigidBody.elements import buildBoundaryAdjacency, usesElementWalls
        boundary = None
        if usesElementWalls(state):
            prior = aux[2] if aux and len(aux) > 2 else self.boundaryAdjacency
            boundary = buildBoundaryAdjacency(state, config.domain, prior, verletScale=config.verletScale)
        rate = computeMomentum(state, config, schemeConfig, adjacency, boundary)
        rate = torch.where(fluid.squeeze(-1), rate, torch.zeros_like(rate))
        return WeaklyCompressibleSystemUpdate(dxdt=None, dvdt=None, drhodt=None, drhodt_kin=rate)
    def _noPenShift(self, config, schemeConfig):
        return noPenShift(self, config, schemeConfig)

    def finalize(self, initialState, dt, returnValues, updateValues, weights = ..., *args, **kwargs):
        self.adjacency = returnValues[-1][0]  # Assuming the adjacency list is the last return value from the derivative function
        # With rigid bodies the aux also returns the boundary lists, their separate contributions, and stage loads.
        self.boundaryAdjacency = returnValues[-1][2] if len(returnValues[-1]) > 2 else None
        lastState = returnValues[-1][1]  # Assuming the state is the second return value from the derivative function
        from warpSPHCore.radiusSearch import ChunkedAdjacency
        if isinstance(self.adjacency, ChunkedAdjacency):
            # Constant diagnostics may alias the accepted input. Finalization
            # must own its destinations before shifting can allocate/fail.
            for name in ('supports','pressures','soundspeeds','surfaceIndicators','surfaceNormals','surfaceLambdas'):
                value = getattr(self.state, name)
                if value is not None:
                    setattr(self.state, name, value.clone())
        self.state.supports.copy_(lastState.supports)

        if self.state.pressures is not None and lastState.pressures is not None:
            self.state.pressures.copy_(lastState.pressures)
        else:
            self.state.pressures = lastState.pressures.clone() if lastState.pressures is not None else None
        if self.state.soundspeeds is not None and lastState.soundspeeds is not None:
            self.state.soundspeeds.copy_(lastState.soundspeeds)
        else:
            self.state.soundspeeds = lastState.soundspeeds.clone() if lastState.soundspeeds is not None else None

        if self.state.surfaceIndicators is not None and lastState.surfaceIndicators is not None:
            self.state.surfaceIndicators.copy_(lastState.surfaceIndicators)
        else:
            self.state.surfaceIndicators = lastState.surfaceIndicators.clone() if lastState.surfaceIndicators is not None else None

        if self.state.surfaceNormals is not None and lastState.surfaceNormals is not None:
            self.state.surfaceNormals.copy_(lastState.surfaceNormals)
        else:
            self.state.surfaceNormals = lastState.surfaceNormals.clone() if lastState.surfaceNormals is not None else None

        if self.state.surfaceLambdas is not None and lastState.surfaceLambdas is not None:
            self.state.surfaceLambdas.copy_(lastState.surfaceLambdas)
        else:
            self.state.surfaceLambdas = lastState.surfaceLambdas.clone() if lastState.surfaceLambdas is not None else None

        config = kwargs.get('config', None)
        schemeConfig = kwargs.get('schemeConfig', None)
        # Boundary rows where their pose puts them before shifting and
        # no-penetration act against them. The integrator's position update
        # moves a wall row with its velocity (e.g. a Dirichlet lid by
        # dt v / 2), which is no wall motion: static rows return to the start
        # of the step, body rows go to the accepted pose. Placement writes the
        # rigid wall velocity, so a prescribed row velocity is applied again
        # on top of it.
        self.state.positions = torch.where(
            (self.state.kinds != 0).unsqueeze(-1),
            initialState.state.positions, self.state.positions)
        # The accepted state's body accelerations at the accepted time, so the
        # walls placed below carry them (each stage set its own).
        if getattr(self.state, 'bodyPoses', None) is not None:
            self.state = setBodyAccelerations(self.state, schemeConfig.gravityConfig, self.t)
        placed = placeBodyParticles(self.state)
        if placed is not self.state:
            self.state = placed
            # Placement wrote the rigid wall velocity: apply prescribed
            # velocities again, on the placed wall and ghost rows only.
            if any('velocities' in (bc.dirichletFunctions or {}) for bc in schemeConfig.boundaryConditions):
                from ..modules.boundaryConditions.bcs import enforceDirichlet
                enforceDirichlet(self, self.t, dt, config, schemeConfig, fields=('velocities',),
                                 rows=self.state.sampledWallRows.placed)
        from ..rigidBody.elements import usesElementWalls
        activeWalls = self.boundaryAdjacency is not None and usesElementWalls(self.state)
        from ..configurations.weaklyCompressible import DualSPHysicsConfig
        if isinstance(schemeConfig, DualSPHysicsConfig):
            from ..modules.dualsphysics.symplectic import correctDensity
            predictor = updateValues[0].predictorWallDensity
            self.state.densities = correctDensity(
                initialState.state.densities, lastState.densities, updateValues[-1].drhodt,
                self.state.kinds, dt, wallStart=returnValues[0][1].densities if predictor is not None else None,
                rho0=schemeConfig.fluid.restDensity)
        dx, drhodt_shift, dudt, duCross = shiftTransport(self, dt, config, schemeConfig)
        self.elementWallShift = None
        self.elementWallImpulse = None
        elementImpulse = self.boundaryAdjacency is not None and schemeConfig.mdbcNoPenShiftMode == 'impulse'
        if self.boundaryAdjacency is not None and (dx is not None or elementImpulse):
            from ..rigidBody.elements import buildBoundaryAdjacency
            # Enclose the unshifted and shifted supports in one list checked
            # at the accepted body pose. Each caller still uses live support.
            searchState = self.state
            if dx is not None and elementImpulse:
                searchState = copy.copy(self.state)
                searchState.supports = self.state.supports + torch.linalg.vector_norm(dx, dim=1)
            self.boundaryAdjacency = buildBoundaryAdjacency(
                searchState, config.domain, self.boundaryAdjacency, verletScale=config.verletScale)
            if dx is not None:
                from ..modules.shifting.elementWall import elementWallShift
                self.elementWallShift = elementWallShift(self.boundaryAdjacency, self.state, config.domain, dx)
                if activeWalls:
                    dx = self.elementWallShift

        # The DualSPHysics corrector has already selected the density for every row.
        if not isinstance(schemeConfig, DualSPHysicsConfig):
            self.state.densities = torch.where(self.state.kinds != 0, lastState.densities, self.state.densities)

        self.state.densities = torch.nan_to_num(
            self.state.densities, nan=schemeConfig.fluid.restDensity,
            posinf=schemeConfig.fluid.restDensity, neginf=schemeConfig.fluid.restDensity
        ).clamp_min(0.05 * schemeConfig.fluid.restDensity)

        loneMask = None
        if getattr(schemeConfig, 'loneDensityReset', False):
            from ..modules.surfaceDetection import detectNoFluidNeighbours
            loneMask = (lastState.kinds == 0) & detectNoFluidNeighbours(lastState, config, self.adjacency)

        if schemeConfig.shiftProperties.active:
            if schemeConfig.shiftProperties.correctdrhodt:
                self.state.densities += drhodt_shift * dt
            if schemeConfig.shiftProperties.correctdvdt:
                self.state.velocities += (dudt + duCross) * dt
            self.state.positions += dx

        if loneMask is not None:
            self.state.densities = torch.where(
                loneMask, torch.full_like(self.state.densities, schemeConfig.fluid.restDensity),
                self.state.densities)

        if elementImpulse:
            from ..modules.mdbc.elementWall import elementWallImpulse
            self.elementWallImpulse = elementWallImpulse(self.boundaryAdjacency, self.state, config)
        nopenshiftDiag = applyNoPenetration(self, initialState, dt, config, schemeConfig,
            restoreGravity=_RESTORE_GRAVITY_ON_CEILING_NOPEN,
            elementImpulse=self.elementWallImpulse if activeWalls else None)

        fluidMask = self.state.kinds == 0
        accelAll = (self.state.velocities - initialState.state.velocities) / dt
        self.stepDiagnostics = _LazyStepDiagnostics(accelAll, fluidMask, nopenshiftDiag)

        return super().finalize(initialState, dt, returnValues, updateValues, weights, *args, **kwargs)
