"""Sod shock hitting a stationary cylinder in a closed two-dimensional channel.

A pressure and density jump between two stationary states creates the right-going
shock, contact discontinuity and left-going rarefaction. With the default
geometry and classic Sod states, the planar shock reaches the cylinder nose at
about t = 0.285. The run continues through impact to t = 0.45, before the
rarefaction reaches the left end. The planar solution gives the incident shock
timing. The flow around the cylinder is two-dimensional.
"""

from __future__ import annotations

import torch

from ...caseUtils.compressible.materialValidation import hostScalars
from ...enumTypes import CompressibleSPHScheme
from ...runner import Case, Parameter, RunContext, caseMain, registerCase
from ..common.parameters import RIEMANN_STATE_PARAMETERS
from ..compressible.common import (
    COMPRESSIBLE_DEFAULTS,
    COMPRESSIBLE_PARAMS,
    compressibleTimestep,
    configureCompressible,
    paramExtraData,
)
from ..compressible.sod import states
from .common import WALL_PARAMS, buildWalledBox, circleSDF, fluidEnergies, walledDomainBounds
from .shockCylinder import setupPlot, updatePlot

__all__ = ['sodCylinderCase']


def _geometry(ctx: RunContext):
    length = ctx.spec.L
    return (0.0, -0.25 * length), (length, 0.25 * length), (0.625 * length, 0.0), 0.075 * length


def configureScheme(ctx: RunContext) -> None:
    lo, hi, _, _ = _geometry(ctx)
    walledDomainBounds(ctx, lo, hi)
    configureCompressible(ctx)

    representation = ctx.param('wallRepresentation')
    if representation not in ('sampled', 'reflected'):
        raise ValueError("wallRepresentation must be 'sampled' or 'reflected'")
    if representation == 'reflected':
        if ctx.scheme is not CompressibleSPHScheme.CRKSPH:
            raise NotImplementedError('Reflected Sod-cylinder walls require CRKSPH')
        ctx.schemeConfig.crkReflectGas = True


def buildSystem(ctx: RunContext):
    lo, hi, centre, radius = _geometry(ctx)
    left, right = states(ctx)
    diaphragm = 0.3 * ctx.spec.L

    def stateAt(x):
        upstream = x[:, 0] < diaphragm
        density = torch.where(upstream, x.new_tensor(left.rho), x.new_tensor(right.rho))
        pressure = torch.where(upstream, x.new_tensor(left.p), x.new_tensor(right.p))
        velocity = torch.zeros_like(x)
        velocity[:, 0] = torch.where(upstream, x.new_tensor(left.v), x.new_tensor(right.v))
        return density, pressure, velocity

    def cylinderSDF(x):
        return circleSDF(x, centre, radius)

    reflected = ctx.param('wallRepresentation') == 'reflected'
    system = buildWalledBox(ctx, lo, hi, stateAt, solidSDF=cylinderSDF, sampleWalls=not reflected)
    if reflected:
        from ...configurations.rigidBody import BCType
        from ..common.weaklyCompressible import attachElementObstacles

        halfSize = (0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]))
        obstacles = (('boxContainer', halfSize, (halfSize[0], 0.0)), ('circle', radius, centre))
        system.state = attachElementObstacles(system.state, obstacles, wallKind=BCType.freeSlip)
    return system


def diagnostics(ctx: RunContext, system) -> dict[str, float]:
    lo, hi, centre, radius = _geometry(ctx)
    state = system.state
    fluid = state.kinds == 0
    positions = state.positions
    discGap = circleSDF(positions, centre, radius)
    outsideBox = ((positions < positions.new_tensor(lo)) | (positions > positions.new_tensor(hi))).any(dim=1)
    return hostScalars(dict(
        fluidEnergies(state),
        minDiscGap=discGap.masked_fill(~fluid, torch.inf).amin(),
        inCylinder=(fluid & (discGap < 0)).sum(),
        outsideBox=(fluid & outsideBox).sum(),
        maxVelocity=torch.linalg.vector_norm(state.velocities, dim=1).masked_fill(~fluid, 0).amax(),
    ))


sodCylinderCase = registerCase(Case(
    name='sodCylinder',
    scheme='CRKSPH',
    description='Sod shock hitting a fixed cylinder in a closed 2D channel.',
    buildSystem=buildSystem,
    configureScheme=configureScheme,
    diagnostics=diagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=paramExtraData,
    timestep=compressibleTimestep,
    extraFields=('internalEnergies', 'supports'),
    defaults=dict(
        COMPRESSIBLE_DEFAULTS,
        caseName='sodCylinder',
        dim=2,
        nx=200,
        L=2.0,
        periodic=False,
        tLimit=0.45,
        plotInterval=10,
    ),
    params=dict(
        COMPRESSIBLE_PARAMS,
        gamma=1.4,
        left_rho=1.0,
        left_pressure=1.0,
        left_velocity=0.0,
        right_rho=0.125,
        right_pressure=0.1,
        right_velocity=0.0,
        wallRepresentation='sampled',
        **WALL_PARAMS,
    ),
    parameterDefinitions={
        **RIEMANN_STATE_PARAMETERS,
        'wallRepresentation': Parameter('string', 'Gas wall representation.', 'wall',
                                        choices=('sampled', 'reflected')),
    },
    simulationParameters={
        'dim': Parameter('integer', 'The shock and cylinder use a planar domain.', choices=(2,)),
        'periodic': Parameter('boolean', 'The channel has solid end and side walls.', choices=(False,)),
    },
    supportedSchemes=('CRKSPH',),
))


if __name__ == '__main__':
    caseMain(sodCylinderCase)
