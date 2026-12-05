"""Periodic freestream wake past a stationary sampled disc."""

from dataclasses import replace

import torch
from warpSPHCore import KernelFunctions
from warpSPHIntegrators.schemes import IntegrationSchemeType, get_scheme

from ...configurations.region import BCType
from ...enumTypes import WeaklyCompressibleSPHScheme
from ...runner import caseMain, registerCase
from ...sample import sampleShellv2
from ..common.weaklyCompressible import (boundaryRegion, buildRegionSystem, domainFluidSdf,
                                         fluidRegion, paramShapeSdf)
from .movingObstacle import movingObstacleCase


def configureScheme(ctx):
    movingObstacleCase.configureScheme(ctx)
    if ctx.scheme == WeaklyCompressibleSPHScheme.sun2017DeltaSPH:
        if ctx.spec.dim != 2 or ctx.param('obstacleShape') != 'circle':
            raise ValueError('Concentric wall sampling requires a two-dimensional circle')
        method = IntegrationSchemeType.rungeKutta4
        if ctx.config.integrationScheme == IntegrationSchemeType.symplecticEuler:
            method = IntegrationSchemeType.symplecticEuler
            ctx.schemeConfig.freezeDiffusionAcrossStages = False
        ctx.config.kernel = KernelFunctions.Wendland2
        ctx.config.integrationScheme = method
        ctx.config.cflFactor = 1.5
        ctx.integrator = get_scheme(method)
        ctx.spec = replace(ctx.spec, kernel=ctx.config.kernel.name, integrationScheme=method.name,
                           cflFactor=ctx.config.cflFactor)


def buildSystem(ctx):
    if ctx.scheme != WeaklyCompressibleSPHScheme.sun2017DeltaSPH:
        return movingObstacleCase.buildSystem(ctx)

    from ...utils import buildDomainDescription

    radius = ctx.param('obstacleSize')
    shellDomain = buildDomainDescription(2 * radius, 2, False, ctx.device, ctx.dtype)
    rings = max(1, round(radius / ctx.config.dx))
    particles, _ = sampleShellv2(rings, shellDomain, ctx.config.targetNeighbors)
    particles = particles._replace(
        positions=particles.positions + particles.positions.new_tensor(ctx.param('obstacleOffset')),
        supports=torch.full_like(particles.supports, ctx.spec.n_h * ctx.config.dx))
    wall = boundaryRegion(ctx, paramShapeSdf(ctx), kind=BCType.noSlip, particles=particles)
    fluidSdf = domainFluidSdf(ctx)
    ctx.scratch['fluidSdf'] = fluidSdf
    return buildRegionSystem(ctx, [fluidRegion(ctx, fluidSdf), wall], ghostPlacement='simple')


def initialConditions(ctx, system):
    movingObstacleCase.initialConditions(ctx, system)
    if ctx.scheme == WeaklyCompressibleSPHScheme.sun2017DeltaSPH and ctx.param('soundSpeed', None) is None:
        speed = float(torch.linalg.vector_norm(system.state.velocities, dim=1).max())
        ctx.schemeConfig.fluid.fixedSoundSpeed = max(ctx.schemeConfig.fluid.fixedSoundSpeed,
                                                      10.0 * max(speed, abs(ctx.param('U_target'))))
        ctx.config.dt = timestep(ctx, system)


def timestep(ctx, system):
    if ctx.scheme != WeaklyCompressibleSPHScheme.sun2017DeltaSPH or ctx.param('soundSpeed', None) is not None:
        return movingObstacleCase.timestep(ctx, system)
    from ...modules.timestep.weaklyCompressible import computeTimestep

    return computeTimestep(system, ctx.config, ctx.schemeConfig, dt=ctx.config.dt,
                           systemUpdate=ctx.scratch.get('lastStageUpdate'))


cylinderWakeCase = registerCase(replace(
    movingObstacleCase,
    name='cylinderWake',
    description='Periodic delta-SPH wake past a stationary sampled no-slip disc.',
    supportedSchemes=('deltaSPH', 'sun2017DeltaSPH'),
    configureScheme=configureScheme,
    buildSystem=buildSystem,
    initialConditions=initialConditions,
    timestep=timestep,
    # The established wake box is 30D by 15D, with the disc at 10D from
    # the inlet. Keep the disc diameter and spacing of the Step 13 study.
    defaults=dict(movingObstacleCase.defaults, caseName='cylinderWake', L=15., nx=960,
                  integrationScheme='rungeKutta2', tLimit=15.),
    params=dict(movingObstacleCase.params, flowDrive='freestream', Ly=7.5,
                obstacleShape='circle', obstacleSize=0.25, obstacleOffset=[-2.5, 0.],
                obstacleOmega=0., markerSize=2),
))


if __name__ == '__main__':
    caseMain(cylinderWakeCase)
