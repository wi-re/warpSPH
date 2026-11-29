"""Lattice initialization shared by the incompressible periodic cases."""

from __future__ import annotations

from warpSPH.configurations.compute import neighborSearchOptions

__all__ = ['relaxLattice']

import sys

import torch


def _maybeProgress(iterable, enabled, description):
    if not enabled:
        return iterable
    try:
        from tqdm.autonotebook import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=description, leave=False)


def relaxLattice(ctx, system, steps: int, dt: float, jitter: float) -> None:
    """Jitter the sampled lattice and pressure-relax it in place.

    Runs `steps` pressure solves on a scratch state with the
    velocities zeroed, displacing positions by `dt**2 * a_p` each time, then
    copies the relaxed positions back onto `system.state`. A no-op when
    `steps` is 0. Native IISPH calibrates uniform masses first and uses its
    own pressure operator; native DFSPH uses its density stage.

    Not for free-surface states: their legitimate kernel density deficit
    would be treated as a bulk density error and compact the surface.
    Jitter only (`shuffleParticles` with `shiftIters=0`) is the safe setup
    for those. The guard rejects a minimum density below `0.9*rho0`.
    """
    if not steps:
        return

    from warpSPHCore import SupportScheme, buildVerletList

    from ..modules import computeDensities, shuffleParticles
    from ..enumTypes import IncompressibleSPHScheme, isDFSPHScheme

    nativeIISPH = (ctx.scheme == IncompressibleSPHScheme.iisph or isDFSPHScheme(ctx.scheme))
    if nativeIISPH:
        from .projection import initializeProjectionDensity
        from ..modules.iisph import computeIISPHContactPoints, solveIISPH
        initializeProjectionDensity(ctx, system)

    state = system.initializeNewState()
    # Region-built states have not yet allocated a pressure carry.
    if state.state.pressures is None:
        state.state.pressures = torch.zeros_like(state.state.densities)
    if jitter:
        seed = ctx.spec.params.get('shuffleSeed')
        generator = None if seed is None else torch.Generator(device=state.state.positions.device).manual_seed(seed)
        state.state.positions = shuffleParticles(state.state, ctx.config, ctx.schemeConfig, 0,
            jitterAmount=jitter, adjacency=system.adjacency, generator=generator)
    state.state.velocities = torch.zeros_like(state.state.velocities)

    from warpSPHCore.radiusSearch import ChunkedAdjacency, buildChunkedVerletList
    if isinstance(system.adjacency, ChunkedAdjacency):
        adjacency = buildChunkedVerletList(state.state, ctx.config.domain,
            policy=system.adjacency.plan.policy, communication=system.adjacency.communication,
            verletScale=1.4, supportMode=SupportScheme.SuperSymmetric,
            storeI=neighborSearchOptions(ctx.config)['storeI'],
            backend=neighborSearchOptions(ctx.config)['backend'])
    else:
        adjacency = buildVerletList(state.state, ctx.config.domain, verletScale=1.4,
            supportMode=SupportScheme.SuperSymmetric, priorNeighborhood=None,
            verbose=False, **neighborSearchOptions(ctx.config))
    from ..modules.analyticBoundary.wallTerms import updateWall
    updateWall(state.state, ctx.config, ctx.schemeConfig)
    state.state.densities = computeDensities(state.state, ctx.config, ctx.schemeConfig,
                                             adjacency)
    rho0 = ctx.schemeConfig.fluid.restDensity
    minDensity = state.state.densities.min().item()
    if minDensity < 0.9 * rho0:
        raise ValueError(
            f'relaxLattice: the jittered state has a free surface '
            f'(min density {minDensity:.4g} < 0.9 * rho0 = {0.9 * rho0:.4g}); the '
            f'pressure relaxation would compact its free surface. '
            f'Jitter only instead (shuffleParticles with shiftIters=0).')

    # `progress` is tri-state (None = auto), so resolve it the same way the
    # runner's own loop does rather than treating None as false.
    showProgress = ctx.spec.progress
    if showProgress is None:
        showProgress = sys.stderr.isatty()
    for _ in _maybeProgress(range(steps), showProgress and not ctx.spec.quiet, 'relaxing'):
        adjacency = buildVerletList(
            state.state,
            ctx.config.domain,
            verletScale=1.4,
            supportMode=SupportScheme.SuperSymmetric,
            priorNeighborhood=adjacency,
            verbose=False,
            **neighborSearchOptions(ctx.config))
        updateWall(state.state, ctx.config, ctx.schemeConfig)
        state.state.densities = computeDensities(state.state, ctx.config, ctx.schemeConfig, adjacency)
        state.state.pressures[:] = 0.0
        if nativeIISPH:
            contactPoints, coverageFailure = computeIISPHContactPoints(state.state, state.contactBoundaryProvider)
            if isDFSPHScheme(ctx.scheme):
                from ..modules.iisph import computeIISPHProjectionGeometry
                from ..modules.dfsph import solveDFSPHProjection
                V, s, G, S, diagonal, contactAdjacency, denominator, _ = computeIISPHProjectionGeometry(
                    state.state, ctx.config, ctx.schemeConfig, adjacency,
                    analyticProvider=state.analyticBoundaryProvider, boundarySupport=state.boundarySupport,
                    contactPoints=contactPoints, contactCoverageFailure=coverageFailure)
                pressure = solveDFSPHProjection(state.state, ctx.config, ctx.schemeConfig, dt, adjacency,
                    V, s, G, S, diagonal, mode='density', velocity=state.state.velocities,
                    contactPoints=contactPoints, contactAdjacency=contactAdjacency,
                    contactDenominator=denominator)
            else:
                pressure = solveIISPH(state.state, ctx.config, ctx.schemeConfig,
                    torch.zeros_like(state.state.velocities), dt, adjacency,
                    analyticProvider=state.analyticBoundaryProvider, boundarySupport=state.boundarySupport,
                    contactPoints=contactPoints, contactCoverageFailure=coverageFailure)
            accel = pressure.acceleration
        else:
            raise ValueError('relaxLattice requires a native incompressible scheme')
        state.state.positions = state.state.positions + dt * dt * accel

    system.state.positions = state.state.positions.clone()
    if isinstance(system.adjacency, ChunkedAdjacency):
        # Ordinary initialization leaves no frozen search history for the RHS.
        system.adjacency = buildChunkedVerletList(system.state, ctx.config.domain,
            policy=system.adjacency.plan.policy, communication=system.adjacency.communication,
            verletScale=ctx.config.verletScale, supportMode=SupportScheme.SuperSymmetric,
            storeI=neighborSearchOptions(ctx.config)['storeI'],
            backend=neighborSearchOptions(ctx.config)['backend'])
