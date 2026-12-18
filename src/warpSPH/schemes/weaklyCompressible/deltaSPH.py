"""The delta-SPH (weakly compressible) step, and delta+-SPH (`Sun2017DeltaSPHConfig`: the shared step with the published operator choices).

`deltaSPH_step` searches the particle adjacency (and, with element bodies, the boundary adjacency) and then evaluates the right-hand side `_deltaSPH_rhs`, eagerly or (with `schemeConfig.cudaGraph`, when
`graphRoute.rhsIsGraphable`) from a CUDA graph. The right-hand side is a list of single-purpose regions (one `record_function` each, numbered in call order,
`[deltaSPH - NN]`):

    density (if unset) -> mDBC density -> continuity wall velocities -> Dirichlet BCs -> weakly compressible EOS -> free-surface
    detection -> gradRho / gradRhoL -> density diffusion -> velocity diffusion -> continuity -> surface-aware pressure force -> forcing
    -> gravity -> mDBC no-penetration shift -> update -> BCs on the update

Regions 12–14 evaluate element mirror viscosity, continuity and pressure. Element-only rosters apply those terms in the stage update;
mixed rosters keep the sampled wall physics and return the element contributions for comparison.

Details worth knowing (each used to be a paragraph of this docstring):

* Continuity uses the physical velocity of free-slip and no-slip walls. Velocity diffusion reconstructs their viscous
  reference velocities separately. The Sun preset uses its own no-slip mirror for viscosity.
* ``gradRho`` / ``gradRhoL`` are computed only when ``schemeConfig.diffusionParams.densityDiffusionTerm`` needs them (``denormalized(Only)`` vs ``deltaSPH`` / ``deltaOnly``).
* ``freezeDiffusionAcrossStages`` (Sun et al. 2017 Sec. 2, the delta+ preset) evaluates the two diffusive terms once per real step and holds them across the RK stages.
* The mDBC no-penetration shift is a velocity correction made an acceleration by ``/ config.dt`` (the real step length, not the stage dt): see region 19.
"""

from warpSPH.configurations.compute import neighborSearchOptions

from ...configurations import SimulationConfig, Sun2017DeltaSPHConfig, WeaklyCompressibleSPHConfig
from ...configurations.weaklyCompressible import DualSPHysicsConfig
from ...enumTypes import DensityDiffusionScheme
from ...modules.dualsphysics.interactions import cpuInteractionRates
from ...configurations.region import BCType, RegionType
from ...systems import WeaklyCompressibleSystem
from ...modules.boundaryConditions import computeForcing, enforceDirichlet, enforceUpdates
from ...modules.deltaSPH.stages import cachedDiffusion, diffusionRates, storeDiffusion
from ...modules.deltaSPH.updates import assembleUpdate, maskFluidUpdate
from ...modules.pressure.renormalization import _gatedPressureRenormalization
from ...modules.density import computeDensities
from ...modules.eos import weaklyCompressibleEOS
from ...modules.gravity import computeGravity, computeBodyForce, bodyForceVector
from ...modules.mdbc import computeBoundaryVelocities, computeMdbcDensity, computeMdbcDensityBand, computeMdbcDensityEnglish2025, computeMdbcNoPenShift
from ...modules.mdbc.velocity import CONTINUITY_WALL_KINDS
from ...modules.mdbc.original import INTEGRATED_WALL_DENSITY, reconstructOriginalMdbc
from ...utils.syncFree import cachedKindIndex
from ...modules.momentum import computeMomentum
from ...rigidBody.elements import boundaryGraphKey, buildBoundaryAdjacency, hasElementBodies, usesElementWalls
from ...rigidBody.loads import BodyLoadChannel, newStageLoads, reduceStageLoads
from ...rigidBody.update import bodyRates, placeBodyParticles, setBodyAccelerations
from ...modules.pressure import computePressureForceSurfaceAware
from ...modules.density.gradRhoL import computeGradRhoL
from ...modules.surfaceDetection import detectFreeSurface
from warpSPHCore import OperationDirection, SupportScheme, buildVerletList
from warpSPHCore.profiling import record_function

import torch

from .graphRoute import graphedRHS, liveConfigKey, rhsIsGraphable
from ...modules.surfaceDetection.stages import surfaceMaskAcrossStages

__all__ = ['deltaSPH_step']

#: (kept for the callers that import the old private names)
_rhsIsGraphable = rhsIsGraphable
_surfaceMaskAcrossStages = surfaceMaskAcrossStages


def deltaSPH_step(
    system: WeaklyCompressibleSystem,
    dt: float,
    config: SimulationConfig,
    schemeConfig: WeaklyCompressibleSPHConfig,
    verbose = False,
    stageIndex = None,
):
    from ...modules.deltaSPH.chunked import checkDeltaChunks
    checkDeltaChunks(system, config, schemeConfig)
    currentSystem = system
    if getattr(schemeConfig, 'mdbcDensityScheme', None) in INTEGRATED_WALL_DENSITY and stageIndex is None:
        stageIndex = int(currentSystem.predictedWallDensity)
    # Each body's acceleration at the stage time, then its wall and ghost rows at the stage's pose.
    if getattr(currentSystem.state, 'bodyPoses', None) is not None:
        currentSystem.state = setBodyAccelerations(currentSystem.state, schemeConfig.gravityConfig, currentSystem.t)
    currentSystem.state = placeBodyParticles(currentSystem.state)
    currentState = currentSystem.state

    with record_function("[warpSPH] - [deltaSPH - 01] adjacency"):
        currentSystem.adjacency = buildVerletList(
            currentState,
            config.domain,
            verletScale=config.verletScale,
            supportMode=SupportScheme.SuperSymmetric,
            priorNeighborhood=currentSystem.adjacency,
            verbose=False,
            **neighborSearchOptions(config))

    if hasElementBodies(currentState):
        # Non-particle bodies: their element lists have a search and lifetime of their own.
        with record_function("[warpSPH] - [deltaSPH - 01] boundary adjacency"):
            currentSystem.boundaryAdjacency = buildBoundaryAdjacency(
                currentState, config.domain, currentSystem.boundaryAdjacency, verletScale=config.verletScale)

    # Everything after the adjacency update is the right-hand side proper; with `schemeConfig.cudaGraph` it is captured once per
    # Verlet-list generation and replayed (graphRoute.py).
    if getattr(schemeConfig, 'cudaGraph', False) and rhsIsGraphable(schemeConfig, stageIndex):
        boundary = currentSystem.boundaryAdjacency
        elementKey = None if boundary is None else boundaryGraphKey(boundary, config.domain)
        return graphedRHS(schemeConfig, _deltaSPH_rhs)(currentSystem, dt, config, schemeConfig, verbose, stageIndex,
                                                       extraKey=(stageIndex, liveConfigKey(schemeConfig), elementKey))
    return _deltaSPH_rhs(currentSystem, dt, config, schemeConfig, verbose, stageIndex)





def _deltaSPH_rhs(
    currentSystem: WeaklyCompressibleSystem,
    dt: float,
    config: SimulationConfig,
    schemeConfig: WeaklyCompressibleSPHConfig,
    verbose = False,
    stageIndex = None,
):
    currentState = currentSystem.state
    adjacency = currentSystem.adjacency
    # This evaluation's force and torque on the rigid bodies and their wall rows; operations add into it.
    stageLoads = newStageLoads(currentState)
    bodyLoads = None if stageLoads is None else stageLoads.bodies

    with record_function("[warpSPH] - [deltaSPH - 02] density"):
        if currentState.densities is None:
            print("Computing densities...")
            currentState.densities = computeDensities(currentState, config, schemeConfig, adjacency)

    densityPerturbation = None
    with record_function("[warpSPH] - [deltaSPH - 03] mDBC density"):
        _mdbcDensityScheme = getattr(schemeConfig, 'mdbcDensityScheme', 'ramped')
        integratedWall = _mdbcDensityScheme in INTEGRATED_WALL_DENSITY
        if integratedWall:
            if _mdbcDensityScheme == 'dualsphysicsOriginal' and stageIndex != 1:
                currentState.densities = reconstructOriginalMdbc(
                    currentState, config, adjacency, schemeConfig.fluid.restDensity)
        elif _mdbcDensityScheme == 'band':
            currentState.densities = computeMdbcDensityBand(currentState, config, schemeConfig, adjacency)
        elif _mdbcDensityScheme == 'english2025':
            # A prescribed density is authoritative, even if its rounded value
            # happens to equal the cloned value. Keep the legacy EOS path for
            # cases with a density Dirichlet condition rather than overriding it
            # with a pre-BC perturbation. No accepted-state cache is introduced.
            carry = not any('densities' in (bc.dirichletFunctions or {})
                            for bc in (getattr(schemeConfig, 'boundaryConditions', ()) or ()))
            if carry:
                currentState.densities, densityPerturbation = computeMdbcDensityEnglish2025(
                    currentState, config, schemeConfig, adjacency, returnPerturbation=True)
            else:
                currentState.densities = computeMdbcDensityEnglish2025(currentState, config, schemeConfig, adjacency)
        else:
            currentState.densities = computeMdbcDensity(currentState, config, schemeConfig, adjacency)

    generic = not isinstance(schemeConfig, Sun2017DeltaSPHConfig)
    wallKinds = None
    if generic and not integratedWall:
        with record_function("[warpSPH] - [deltaSPH - 04] continuity wall velocities"):
            currentState.velocities = computeBoundaryVelocities(currentState, config, schemeConfig, adjacency,
                                                                wallKinds=CONTINUITY_WALL_KINDS)
        if any(region.type == RegionType.Boundary and region.kind in (BCType.freeSlip, BCType.noSlip)
               for region in getattr(config, 'regions', ())):
            wallKinds = (BCType.freeSlip, BCType.noSlip)

    with record_function("[warpSPH] - [deltaSPH - 05] Dirichlet BCs"):
        enforceDirichlet(currentSystem, currentSystem.t, config.dt, config, schemeConfig)

    with record_function("[warpSPH] - [deltaSPH - 06] EOS"):
        currentState.pressures = weaklyCompressibleEOS(currentState, schemeConfig, densityPerturbation=densityPerturbation)

    boundary = currentSystem.boundaryAdjacency
    with record_function("[warpSPH] - [deltaSPH - 08] free-surface detection"):
        fs, fsm, n, renormalizationState_, lMin = detectFreeSurface(currentState, config, schemeConfig, schemeConfig.surfaceDetectionConfig, adjacency, returnNormals=True,
            boundaryAdjacency=boundary if usesElementWalls(currentState) else None)
        currentState.surfaceIndicators = (fsm > 0.5).to(torch.int32)
        currentState.surfaceNormals = n
        currentState.surfaceLambdas = lMin
        surfaceMaskAcrossStages(currentState, dt, schemeConfig, stageIndex, currentSystem.t, owner=getattr(currentSystem, "deltaStages", None))

    pressureRenormalizationState = None
    if getattr(schemeConfig, 'pressureForceRenormalized', False):
        pressureRenormalizationState = _gatedPressureRenormalization(currentState, config, adjacency, renormalizationState_)
    owner = getattr(currentSystem, "deltaStages", None)
    gateDiffusion = (isinstance(schemeConfig, DualSPHysicsConfig)
                     and schemeConfig.diffusionParams.densityDiffusionTerm != DensityDiffusionScheme.dualsphysicsNone
                     and not schemeConfig.shiftProperties.active)
    # An explicitly frozen second stage reuses the already gated diffusion.
    # Its continuity and pressure still use the current stage's particle state.
    if gateDiffusion and cachedDiffusion(schemeConfig, owner, stageIndex) is None:
        drhodt, dvdt_pressure, dvdt_diss, drhodt_diss = cpuInteractionRates(
            currentState, config, schemeConfig, adjacency, renormalization=pressureRenormalizationState,
            stageLoads=stageLoads, boundaryVelocitiesPrepared=generic, wallKinds=wallKinds, time=currentSystem.t)
        storeDiffusion(schemeConfig, owner, drhodt_diss, dvdt_diss)
    else:
        drhodt_diss, dvdt_diss = diffusionRates(
            currentState, config, schemeConfig, adjacency, renormalizationState_, stageIndex, owner=owner,
            boundaryVelocitiesPrepared=generic, wallKinds=wallKinds, time=currentSystem.t)
        drhodt = computeMomentum(
            currentState, config, schemeConfig, adjacency,
            operationMode=OperationDirection.AllToFluid if integratedWall else OperationDirection.AllToAll)
        dvdt_pressure = computePressureForceSurfaceAware(
            currentState, config, schemeConfig, adjacency,
            renormalizationState=pressureRenormalizationState, stageLoads=stageLoads)

    wallViscosity = None
    if boundary is not None:
        from ...modules.deltaSPH.elementWall import viscosityWallAcceleration
        with record_function("[warpSPH] - [deltaSPH - 12] element viscosity"):
            wallViscosity = viscosityWallAcceleration(boundary, currentState, config,
                                                       schemeConfig, stageLoads)

    with record_function("[warpSPH] - [deltaSPH - 13] continuity"):
        wallRate = None
        if boundary is not None:
            from ...modules.momentum.elementWall import continuityWallRate

            wallRate = continuityWallRate(boundary, currentState, config.domain, config.kernel,
                                          mirrored=schemeConfig.elementMirrorPressure)

    with record_function("[warpSPH] - [deltaSPH - 14] pressure force"):
        wallPressure = None
        if boundary is not None:
            from ...modules.pressure.elementWall import pressureWallAcceleration

            pressureGradients = None
            if not schemeConfig.elementMirrorPressure:
                pressureGradients = computeGradRhoL(currentState, config, schemeConfig, adjacency,
                                                    renormalizationState_, field=currentState.pressures)
            wallPressure = pressureWallAcceleration(boundary, currentState, config, schemeConfig,
                                                    pressureGradients, stageLoads,
                                                    renormalizationState=pressureRenormalizationState)

    with record_function("[warpSPH] - [deltaSPH - 17] forcing"):
        forcing = computeForcing(currentSystem, config.dt, currentSystem.t, config, schemeConfig)
        dvdt_forcing = forcing / currentState.masses.view(-1,1)

    with record_function("[warpSPH] - [deltaSPH - 18] gravity"):
        gravity = computeGravity(currentState, config, schemeConfig, adjacency, bodyLoads=bodyLoads)
        if stageLoads is not None:
            # The weight of each dynamic body is evaluated, zero or not.
            for row, body in enumerate(currentState.rigidBodies):
                if body.dynamic:
                    stageLoads.measured[row, BodyLoadChannel.gravity].fill_(True)
        dvdt_gravity = gravity
        if bodyForceVector(schemeConfig) is not None:
            dvdt_gravity = gravity + computeBodyForce(currentState, schemeConfig)          # the channel driver: momentum only, not in the density diffusion's hydrostatic term

    with record_function("[warpSPH] - [deltaSPH - 19] mDBC no-penetration shift"):
        # Only the `'derivative'` placement contributes here; `'finalize'` applies the correction once per step in `WeaklyCompressibleSystem.finalize` instead
        # (DualSPHysics' structure), and `'off'` drops it (DELTASPH_VALIDATION_PLAN 5.9).
        if getattr(schemeConfig, 'mdbcNoPenShiftMode', 'derivative') == 'derivative':
            nopenshift = computeMdbcNoPenShift(currentState, config, schemeConfig, adjacency)
            # `config.dt`, the real step length -- NOT the stage `dt` this function was called with. `nopenshift` is a *velocity* correction, so `/dt` makes it an
            # acceleration the integrator multiplies by the step length again; with the full step those cancel and the particle gets exactly the intended correction,
            # with a stage `dt` they do not. `symplecticEuler` calls the derivative with `dt/2` but updates with `dt`, so the correction landed at **2x** in every stage.
            dvdt_nopenshift = nopenshift / config.dt
        else:
            dvdt_nopenshift = torch.zeros_like(currentState.velocities)

    with record_function("[warpSPH] - [deltaSPH - 20] update"):
        if boundary is not None and usesElementWalls(currentState):
            drhodt = drhodt + wallRate
            dvdt_pressure = dvdt_pressure + wallPressure
            if wallViscosity is not None:
                dvdt_diss = dvdt_diss + wallViscosity
        update = assembleUpdate(currentState, dvdt_pressure, dvdt_forcing, dvdt_gravity,
                                dvdt_diss, dvdt_nopenshift, drhodt, drhodt_diss)
        reduceStageLoads(stageLoads, currentState, boundary)
        update.dBodyPoses, update.dBodyVelocities = bodyRates(currentState, bodyLoads)

    with record_function("[warpSPH] - [deltaSPH - 21] enforce updates"):
        enforceUpdates(update, currentSystem, config.dt, currentSystem.t, config, schemeConfig)
        maskFluidUpdate(update, currentState.kinds)
        if integratedWall:
            walls = cachedKindIndex(currentState.kinds, 1, config)
            if walls.numel():
                # Stock's boundary continuity uses fluid contributors only.
                wallContinuity = computeMomentum(
                    currentState, config, schemeConfig, adjacency,
                    operationMode=OperationDirection.FluidToBoundary)
                update.drhodt = update.drhodt + wallContinuity
                if stageIndex != 1:
                    update.predictorWallDensity = currentState.densities.index_select(0, walls)
    if stageLoads is None:
        return update, adjacency, currentState
    # With rigid bodies: the element lists, their separate contributions, and the stage loads.
    if boundary is None:
        return update, adjacency, currentState, boundary, wallRate, wallPressure, stageLoads
    return update, adjacency, currentState, boundary, wallRate, wallPressure, wallViscosity, stageLoads
