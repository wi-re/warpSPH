"""State/system pair for the CompSPH scheme (Owen's compatible-energy
compressible formulation, `schemes/compressible/compSPH.py` and, sharing this state,
`schemes/compressible/crkSPH.py`/`schemes/weaklyCompressible/deltaSPH.py`). Extends the base particle fields
with internal energy as the integrated quantity plus EOS outputs
(pressure/soundspeed/entropy/total energy), the CullenDehnen2010
shock-detector state (`divergence`, `alpha0s`/`alphas`), and the pairwise
accel/energy-partition arrays (`ap_ij`/`av_ij`/`f_ij`), which a stage hands to
`modules/compSPH/pairWork` (cleared from the stage state afterwards) to keep energy exchange
compatible between neighbors. There is no
`CompSPHSystemUpdate` here -- callers build a `compressibleMonaghan.
CompressibleSystemUpdate` instead (its commented-out draft below is dead).
`CompSPHSystem.finalize` only runs the multistep energy correction when
`schemeConfig.compatibleEnergy` is set.
"""

from warpSPH.configurations.compute import neighborSearchOptions

from .identity import ParticleIdentityState
from ..rigidBody.elements import placeElementGroups, usesElementWalls
from ..rigidBody.update import updateBodyPoses, updateBodyVelocities
from warpSPHIntegrators.state import BaseIntegrationSystem, BaseState, ComponentUpdateSpec, PositionUpdateSpec, constant, get_reference_state, integrated, reference_state
from warpSPHIntegrators.state.fields import update_component, update_position
from dataclasses import dataclass
import torch
from typing import Optional
from warpSPHCore import *
from warpSPHCore.profiling import record_function
from warpSPHCore import verletUsage, buildVerletList, SupportScheme
from types import SimpleNamespace

__all__ = ['CompSPHState', 'CompSPHSystem']


@dataclass
class CompSPHState(ParticleIdentityState):
    positions : torch.Tensor = integrated('dxdt', tags=('position',))
    velocities: torch.Tensor = integrated('dvdt', tags=('velocity',))
    supports : torch.Tensor = constant(tags=('particle_support',))
    masses : torch.Tensor = constant(tags=('particle_mass',))
    densities : torch.Tensor = constant(tags=('particle_density',))

    kinds : torch.Tensor = constant(tags=('particle_kind',))
    materials : torch.Tensor = constant(tags=('particle_material',))
    UIDs : torch.Tensor = constant(tags=('particle_UID',))
    UIDcounter : int = constant(tags=('particle_UIDcounter',))

    internalEnergies : torch.Tensor = integrated('dudt', tags=('internalEnergy',))
    crkMassDensities: Optional[torch.Tensor] = integrated('drhodt', tags=('crk_density',), default=None)
    crkVolumes: Optional[torch.Tensor] = integrated('dVdt', tags=('crk_volume',), default=None)
    crkQGradient: Optional[torch.Tensor] = constant(tags=('crk_Q_gradient',), default=None)
    totalEnergies : torch.Tensor = constant(tags=('energy',), default=None)
    entropies : torch.Tensor = constant(tags=('entropy',), default=None)
    pressures : torch.Tensor = constant(tags=('pressure',), default=None)
    soundspeeds : torch.Tensor = constant(tags=('soundSpeed',), default=None)

    divergence : torch.Tensor = constant(tags=('velocity_divergence',), default=None)
    alpha0s: torch.Tensor = constant(tags=('alpha0',), default=None)
    alphas: torch.Tensor = constant(tags=('alpha',), default=None)
    # step-boundary switches (Rosswog2020): entropy s^{n-1} and its time, and the last
    # step's entropy rate (Eq. 16); set by the system's finalize, None for the others
    entropiesPrev: torch.Tensor = constant(tags=('entropy_previous',), default=None)
    entropiesPrevTime: float = constant(tags=('entropy_previous_time',), default=None)
    entropyRates: torch.Tensor = constant(tags=('entropy_rate',), default=None)
    # Sphenix2022 (step-boundary): div v at the previous step boundary and its time (Eq. 22)
    divergencePrevStep: torch.Tensor = constant(tags=('velocity_divergence_previous',), default=None)
    divergencePrevStepTime: float = constant(tags=('velocity_divergence_previous_time',), default=None)
    # Wadsley2017: the stage's detector values (Eqs. 24, 28, v_sig) and D at the previous step boundary (dD/dt)
    wadsleyD: torch.Tensor = constant(tags=('wadsley_D',), default=None)
    wadsleyXi: torch.Tensor = constant(tags=('wadsley_xi',), default=None)
    wadsleyVsig: torch.Tensor = constant(tags=('wadsley_vsig',), default=None)
    wadsleyDPrev: torch.Tensor = constant(tags=('wadsley_D_previous',), default=None)
    wadsleyDPrevTime: float = constant(tags=('wadsley_D_previous_time',), default=None)

    ap_ij: torch.Tensor = constant(tags=('pairwise_acceleration',), default=None)
    av_ij: torch.Tensor = constant(tags=('pairwise_acceleration',), default=None)
    f_ij: torch.Tensor = constant(tags=('pairwise_energy_partition',), default=None)

    # unit wall normals (fluid -> wall) of the solid rows, zero on fluid rows; None
    # when the case gives no geometry (modules/compressibleWall then estimates them)
    wallNormals: torch.Tensor = constant(tags=('wall_normal',), default=None)
    # Opt-in layout route owns fixed wall volumes with the particle, so a
    # config's old row cache cannot follow a new order or a restart.
    wallVolumes: Optional[torch.Tensor] = constant(default=None)

    # Accepted prescribed-state projection: thermal and kinetic energy exchange.
    boundaryProjectionBudget: Optional[torch.Tensor] = constant(default=None)

    rigidBodies: tuple = constant(default=(), tags=('rigid_bodies',))
    sampledWallRows: object = constant(default=None)
    bodyPoses: Optional[torch.Tensor] = integrated('dBodyPoses', default=None, tags=('body_pose',))
    bodyVelocities: Optional[torch.Tensor] = integrated('dBodyVelocities', default=None, tags=('body_velocity',))
    bodyAccelerations: Optional[torch.Tensor] = constant(default=None, tags=('body_acceleration',))


# from .compressibleMonaghan import CompressibleSystemUpdate
# from ..configurations.compSPHConfig import CompSPHConfig
# from ..configurations.simulationConfig import SimulationConfig
# from ..enumTypes import EnergyScheme
# @dataclass
# class CompressibleSystemUpdate:
#     dxdt: torch.Tensor = tagged(tags=('position_derivative',))
#     dvdt: torch.Tensor = tagged(tags=('velocity_derivative',))
#     dudt: torch.Tensor = tagged(tags=('internalEnergy_derivative',))
#     dEdt: torch.Tensor = tagged(tags=('totalEnergy_derivative',))
#     drhodt: torch.Tensor = tagged(tags=('density_derivative',))

from ..modules.compSPH.pairWork import PairWork, RerunRequest, beginPairWork, energyIncrement, STAGE_ZERO_REBUILD_SLACK
from ..modules.compSPH.supportGrid import (RADIUS_HEADROOM, SupportGrid, supportGridScale, ensureSupportGrid, growForRequiredReach, growIfOutgrown, pairListCapacity, pairListGridFactory,
                                           rebuildNeeded, solvesOnGrid, takeListGridFlags)
from ..utils.stepDecisions import StepDecision, recordingStepDecisions


@dataclass
class CompSPHSystem(BaseIntegrationSystem):
    state: CompSPHState = reference_state(tags=('physics_state',))
    adjacency: Optional[AdjacencyList] = None
    domain: Optional[DomainDescription] = None
    t: float = 0.0
    #: the step's running compatible-energy sum, shared (by reference) by the stage systems of one step
    pairWork: Optional[PairWork] = None
    #: the fixed-shape grid the support solve runs on (one per run; replaced when the supports outgrow its radius)
    supportGrid: Optional[SupportGrid] = None
    #: the grid the pair-list rebuilds search (fixed-shape, graph-replayed; one per run)
    listGrid: Optional[SupportGrid] = None
    #: set by `finalize` when the step has to be run again (the pair list changed between stages)
    rerunRequest: Optional[torch.Tensor] = None
    #: Optional body sources; appended to preserve positional construction.
    sourceTerms: object = None
    #: Optional private compute-list/layout ownership, installed only by MortonStepper.
    spatialContext: object = None
    #: Keep UID-ordered frame export after leaving the optional compute cache.
    canonicalExport: bool = False
    #: Opt-in continuation adapters retain raw derivatives needed by Adams
    #: history; the legacy path keeps its step-average diagnostic replacement.
    retainStageDerivatives: bool = False
    boundaryAdjacency: object = None
    stageLoads: object = None

    def initialize(self, dt, *args, stageWeights=None, rerun=None, **kwargs):
        # A plain driver can safely leave the optional adapter: public adjacency
        # is either in this state order or None. Never carry an old private cache.
        self.spatialContext = None
        schemeConfig = kwargs.get('schemeConfig')
        if getattr(schemeConfig, 'crkEvolution', 'summation') in ('spheral', 'paper') and rerun is None:
            from ..modules.crk.evolution import prepareStep
            prepareStep(self, kwargs['config'], schemeConfig)
        elif getattr(schemeConfig, 'crkEvolution', 'summation') not in ('spheral', 'paper'):
            self.state.crkMassDensities = self.state.crkVolumes = None
        self.pairWork = beginPairWork(stageWeights, rerun)
        if getattr(schemeConfig, 'crkViscosityGradient', 'current') == 'cached':
            self.pairWork.crkQGradient = self.state.crkQGradient
        if self.supportGrid is None:
            self.supportGrid = SupportGrid()
        if self.listGrid is None:
            self.listGrid = SupportGrid()
        self.rerunRequest = None
        if recordingStepDecisions() is not None:
            # a captured step reads only flags it computes itself: the ones left by earlier eager steps are not graph
            # outputs (their memory is free once these references are gone)
            self.supportGrid.pending, self.listGrid.pending = [], []
        return super().initialize(dt, *args, **kwargs)

    def preprocess(self, initialState, dt, *args, **kwargs):
        from ..modules.compressibleStage import preprocessCompressibleStage
        preprocessCompressibleStage(self, kwargs.get('config'), kwargs.get('schemeConfig'), kwargs.get('stageIndex'))
        return super().preprocess(initialState, dt, *args, **kwargs)

    def initializeNewState(self, *args, verbose=False, **kwargs):
        state = get_reference_state(self)
        if verbose:   # self.t may be a device tensor: format it only when printing
            print(f'Initializing new state [t={self.t}]')
        return CompSPHSystem(state=state.initializeNewState(), adjacency=self.adjacency, t=self.t, domain=self.domain,
                             pairWork=self.pairWork, supportGrid=self.supportGrid, listGrid=self.listGrid, sourceTerms=self.sourceTerms, spatialContext=self.spatialContext, canonicalExport=self.canonicalExport, retainStageDerivatives=self.retainStageDerivatives,
                             boundaryAdjacency=self.boundaryAdjacency)
    
    def apply_position_update(self, update, spec: PositionUpdateSpec, **kwargs):
        update_position(self, update, spec, 'position', 'position_derivative', 'velocity', 'velocity_derivative')
        if usesElementWalls(self.state):
            updateBodyPoses(self, update, spec)
        return self

    def apply_velocity_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        update_component(self, update, spec, 'velocity', 'velocity_derivative')
        if usesElementWalls(self.state):
            updateBodyVelocities(self, update, spec)
        return self

    def apply_quantity_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        updatedsystem = update_component(self, update, spec, 'internalEnergy', 'internalEnergy_derivative')
        if self.state.crkMassDensities is not None:
            from ..modules.crk.evolution import updateContinuityState
            updateContinuityState(self, update, spec, kwargs['config'],kwargs.get('schemeConfig'))
        # updatedsystem = update_component(updatedsystem, update, spec, 'totalEnergy', 'totalEnergy_derivative')
        # updatedsystem = update_component(updatedsystem, update, spec, 'density', 'density_derivative')
        return updatedsystem

    def apply_state_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        # Note: DO NOT advance self.t here. Time is managed by the integrator.
        from ..modules.crk.energyControl import energyBeforeUpdate
        energy = energyBeforeUpdate(self, update, spec, kwargs.get('schemeConfig'))
        position_spec = PositionUpdateSpec(derivative_dt=spec.derivative_dt, blend=spec.blend)
        self.apply_position_update(update, position_spec, **kwargs)
        self.apply_velocity_update(update, spec, **kwargs)
        self.apply_quantity_update(update, spec, **kwargs)
        if energy is not None:
            self.state.internalEnergies = energy
        return self
    
    def captureAborted(self):
        """A recording that failed leaves the flags its stages noted in the holders; their memory belongs to the graph that is gone."""
        for holder in (self.supportGrid, self.listGrid):
            if holder is not None:
                holder.pending = []

    def prepareCapture(self, config):
        """Make the support grid the capture will read (sizing it reads the supports: not possible while recording)."""
        if self.supportGrid is not None:
            ensureSupportGrid(self.supportGrid, self.state, config, scale=supportGridScale(self.state))

    def graphKey(self):
        """What else a captured step is bound to: the grids whose static buffers it reads (a new grid is a recapture, as is a
        pending request for a larger support grid, which the capture makes)."""
        support, pairs = self.supportGrid, self.listGrid
        from ..rigidBody.elements import boundaryGraphKey
        elements = None if self.boundaryAdjacency is None else boundaryGraphKey(self.boundaryAdjacency, self.domain)
        return (elements, id(support.build) if support else None, id(pairs.build) if pairs else None,
                bool(support and support.needsResize))

    def _replayDecision(self, values, nInStep, nGrid, config, schemeConfig, imageReach, checkSupportGrid) -> StepDecision:
        """What a graphed step does with the numbers `finalize` would have read (see `utils/stepDecisions.py`): the values
        are [in-step flags..., list-grid-too-small flags..., required reflected reach (if any),
        a support-grid limit was binding, buffer usage]."""
        listGrid, supportGrid = self.listGrid, self.supportGrid

        def redo(host):
            gridEnd = nInStep + nGrid
            growSupport = checkSupportGrid and growForRequiredReach(supportGrid, host[gridEnd])
            return growSupport or any(host[:gridEnd])

        def apply(host, system):
            if host[-2]:
                supportGrid.minRadius = RADIUS_HEADROOM * supportGrid.radius        # the next capture makes the larger grid
            if rebuildNeeded(listGrid, host[-1]):
                supports = system.state.supports if imageReach is None else imageReach
                rebuilt = SimpleNamespace(positions=system.state.positions, supports=supports)
                for attempt in range(2):
                    system.adjacency = buildVerletList(
                        rebuilt,
                        config.domain,
                        verletScale=config.verletScale,
                        supportMode=SupportScheme.SuperSymmetric,
                        priorNeighborhood=system.adjacency,
                        forceRebuild=True,
                        capacity=pairListCapacity(schemeConfig),
                        **neighborSearchOptions(config, gridFactory=pairListGridFactory(listGrid, rebuilt, config)))
                    tooSmall = takeListGridFlags(listGrid)          # nothing replays the next step's finalize to read these
                    if not tooSmall or not bool(torch.stack(tooSmall).any()):
                        break
                    listGrid.minRadius = 2.0 * listGrid.radius

        def hostState():
            saved = [(h, dict(vars(h))) for h in (listGrid, supportGrid)]

            def restore():
                for holder, attrs in saved:
                    vars(holder).update(attrs)
            return restore

        return StepDecision(values=values, redo=redo, apply=apply, hostState=hostState)

    def finalize(self, initialState, dt, returnValues, updateValues, weights=None, config=None, schemeConfig=None, *args, **kwargs):
        # Implicit history drivers finalize one endpoint instead of an RK stage
        # combination. Their native-energy path needs the same last-stage carry
        # and switch hooks; compatible pair work requires explicit RK weights.
        if weights is None:
            if schemeConfig.compatibleEnergy:
                raise ValueError('endpoint-only finalization requires compatibleEnergy=False')
            returnValues, updateValues = [returnValues], [updateValues]
        self.adjacency = returnValues[-1][0]  # Assuming the adjacency list is the last return value from the derivative function
        if len(returnValues[-1]) >= 4 and self.state.rigidBodies:
            self.boundaryAdjacency, self.stageLoads = returnValues[-1][2:4]
        # Copy the last substeps values into the current state to ensure the final state is correct
        lastState = returnValues[-1][1]  # Assuming the state is the second return value from the derivative function
        # General attributes

        # print(returnValues)
        # for r, rv in enumerate(returnValues):
        #     print(f'Index: {r}: type(rv): {type(rv)}')
        #     for item in rv:
        #         print(f'\ttype(item): {type(item)}')

        
        # Grid mode: ONE host read per step. The in-step flags (was the list long enough for every stage?) and the
        # step-end flag (is it still long enough, with half the Verlet buffer to spare, for the NEXT step's stages?)
        # come back together; a failing in-step flag repeats the step with the list validated at every stage, a failing
        # step-end flag rebuilds the list now, so the next step starts on a list that needs no check.
        rebuildForNextStep = False
        recording = recordingStepDecisions()
        gridPairs = solvesOnGrid(schemeConfig) and self.pairWork is not None
        imageReach = None
        boundary = self.boundaryAdjacency
        if boundary is not None and config.domain.dim == 2 and usesElementWalls(self.state):
            # The stages have consumed their geometry. Validate at the integrated
            # poses and at the physical supports the state carries into the next step.
            from ..modules.compressibleWall.crkIncident import validateCRKReflection
            search = SimpleNamespace(positions=self.state.positions, supports=lastState.supports)
            placeElementGroups(self.state, boundary)
            continuation = validateCRKReflection(search, config.domain, boundary)
            if gridPairs:
                from ..modules.adaptiveSupport.optimalSupportOwen import imageSearchState
                imageReach = imageSearchState(search, config.domain, continuation).supports
        if gridPairs:
            with record_function("[warpSPH] - [compSPH finalize - 00] list flags"):
                supports = lastState.supports if imageReach is None else imageReach
                usage = verletUsage(self.state.positions, supports, self.adjacency, config.domain, config.verletScale)
                inStep = [f.to(usage.dtype) for f in (self.pairWork.flags or [])]
                listGridTooSmall = [f.to(usage.dtype) for f in takeListGridFlags(self.listGrid)]   # the list came from a too-small grid
                checks = inStep + listGridTooSmall
                gridEnd = len(checks)
                reach = self.pairWork.supportGridReach
                if reach is not None:
                    checks.append(reach)
                if recording is not None:
                    # the step is being recorded into a CUDA graph: nothing is read here. The same numbers are read ONCE after
                    # each replay, together with the step time (utils/stepDecisions.py), and acted on there
                    outgrown = self.supportGrid.pending or []
                    self.supportGrid.pending, self.supportGrid.age = [], 0
                    anyOutgrown = torch.stack([f.to(usage.dtype) for f in outgrown]).max() if outgrown else torch.zeros_like(usage)
                    recording.append(self._replayDecision(torch.stack(checks + [anyOutgrown, usage]),
                                                          len(inStep), len(listGridTooSmall), config, schemeConfig,
                                                          imageReach, reach is not None))
                    values = None
                else:
                    values = torch.stack(checks + [usage]).tolist()
            if values is not None:
                growSupport = reach is not None and growForRequiredReach(self.supportGrid, values[gridEnd])
                if growSupport:
                    del self.supportGrid.pending[self.pairWork.supportGridPendingStart:]
                    if self.pairWork.conservative:
                        raise RuntimeError(
                            f'Reflected Owen grid retry requires radius {values[gridEnd]}, '
                            f'but the grid covers {self.supportGrid.searchRadius}')
                if growSupport or any(values[:gridEnd]):
                    growList = any(values[len(inStep):gridEnd])
                    if growList:
                        self.listGrid.minRadius = 2.0 * self.listGrid.radius
                    self.rerunRequest = RerunRequest(halfVelocity=None, conservative=True, rebuildList=growList)
                    return self
                rebuildForNextStep = rebuildNeeded(self.listGrid, values[-1])
        from ..modules.crk.energyControl import enabled as controlledEnergy
        if schemeConfig.compatibleEnergy and not controlledEnergy(schemeConfig):
            with record_function("[warpSPH] - [compSPH finalize - 01] compatible energy"):
                delta_u, rerun = energyIncrement(self.pairWork, initialState.state, updateValues, weights, dt)
            if rerun is not None:
                # the pair list changed between stages: the integrator repeats the step with this half-step velocity
                self.rerunRequest = rerun
                return self
            self.state.internalEnergies = initialState.state.internalEnergies + delta_u * dt
        if self.supportGrid is not None and recording is None:
            # Material contacts expose support-radius clipping. Graph replays
            # grow on the first binding flag; use that same schedule eagerly
            # so the two paths do not evolve with different clipped supports.
            growIfOutgrown(self.supportGrid, immediate=schemeConfig.materials is not None)

        # solid wall rows (modules/compressibleWall): the state of the last stage, not an
        # integrated one -- their pair work went to the fluid (f_ij = 1), and their mass
        # is density-dependent while masses is tagged constant
        solid = self.state.kinds != 0
        self.state.internalEnergies = torch.where(solid, lastState.internalEnergies, self.state.internalEnergies)
        self.state.masses.copy_(lastState.masses)

        self.state.supports.copy_(lastState.supports)
        if getattr(schemeConfig, 'crkViscosityGradient', 'current') == 'cached':
            self.state.crkQGradient = lastState.crkQGradient
        if self.state.crkMassDensities is None:
            self.state.densities.copy_(lastState.densities)
        else:
            self.state.densities = self.state.crkMassDensities

        # Compatible pair work changes u after the last RHS. The common CRK
        # profile reports thermodynamics of the accepted state. Sourced
        # systems already refresh these fields after applying their work.
        if getattr(schemeConfig, 'commonDefaults', False) and self.sourceTerms is None:
            from ..modules.eos import refreshEOS
            s = self.state
            refreshEOS(s, schemeConfig)
            s.totalEnergies = s.masses * (s.internalEnergies + .5 * s.velocities.square().sum(-1))
        else:
            self.state.totalEnergies.copy_(lastState.totalEnergies)
            self.state.entropies.copy_(lastState.entropies)
            self.state.pressures.copy_(lastState.pressures)
            self.state.soundspeeds.copy_(lastState.soundspeeds)
            if getattr(schemeConfig, 'materials', None) is not None:
                from ..modules.eos import refreshEOS
                refreshEOS(self.state, schemeConfig)

        # Information for artificial viscosity switches
        self.state.divergence.copy_(lastState.divergence)
        self.state.alpha0s.copy_(lastState.alpha0s)
        self.state.alphas.copy_(lastState.alphas)
        if self.sourceTerms is not None:
            from ..modules.forcing.primitive import finishSources
            finishSources(self, initialState, updateValues, weights, dt, schemeConfig,
                          compatible=schemeConfig.compatibleEnergy)
        from ..modules.boundaryConditions.thermal import finishThermalDirichlet
        finishThermalDirichlet(self, dt, config, schemeConfig)
        from ..modules.shockCapturing.wrapper import advanceViscositySwitchStep  # (circular at import time)
        advanceViscositySwitchStep(self, initialState, returnValues, schemeConfig, config)

        if rebuildForNextStep:
            with record_function("[warpSPH] - [compSPH finalize - 02] list for the next step"):
                supports = self.state.supports if imageReach is None else imageReach
                rebuilt = SimpleNamespace(positions=self.state.positions, supports=supports)
                self.adjacency = buildVerletList(
                    rebuilt,
                    config.domain,
                    verletScale=config.verletScale,
                    supportMode=SupportScheme.SuperSymmetric,
                    priorNeighborhood=self.adjacency,
                    forceRebuild=True,
                    capacity=pairListCapacity(schemeConfig),
                    **neighborSearchOptions(config, gridFactory=pairListGridFactory(self.listGrid, rebuilt, config)))

        if not self.retainStageDerivatives:
            updateValues[-1].dudt = (self.state.internalEnergies - initialState.state.internalEnergies) /dt

        return super().finalize(initialState, dt, returnValues, updateValues, weights, config, schemeConfig, *args, **kwargs)
