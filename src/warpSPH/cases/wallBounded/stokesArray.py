"""Body-force driven flow through a square periodic array of cylinders."""

import torch
from warpSPHCore.math import periodic_difference

from ...configurations.moduleConfigurations.gravity import GravityType
from ...configurations.region import BCType
from ...enumTypes import PressureForceScheme, ViscosityTerm
from ...runner import Case, Parameter, caseMain, registerCase
from ..common.parameters import WEAKLY_COMPRESSIBLE_PARAMETERS
from ..common.plotting import particlePlot
from ..common.weaklyCompressible import (
    VELOCITY_DENSITY_FIELDS, WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS,
    attachElementObstacles, boundaryRegion, buildRegionSystem, configureWeaklyCompressible,
    domainFluidSdf, fluidRegion, paramExtraData, setupTimestep, shapeSdf,
)


def configureScheme(ctx):
    configureWeaklyCompressible(ctx)
    model = ctx.schemeConfig
    # Match the DualSPHysics input. The sampled mDBC2 reconstruction also
    # reads this acceleration when extending pressure to the wall.
    model.gravityConfig.active = True
    model.gravityConfig.type = GravityType.Directional
    model.gravityConfig.direction = [1., 0.]
    model.gravityConfig.magnitude = ctx.param('acceleration')
    model.shiftProperties.active = False
    model.mdbcNoPenShiftMode = 'off'
    model.mdbcDensityScheme = 'english2025'
    model.diffusionParams.viscousTerm = ViscosityTerm.morris1997
    model.pressureForceTerm = PressureForceScheme.nonConservative
    model.elementMirrorPressure = True


def buildSystem(ctx):
    radius = ctx.param('radius')
    # Reserve half a lattice spacing for the fluid centres in either release.
    cut = shapeSdf('circle', radius + ctx.config.dx / 2)
    regions = [fluidRegion(ctx, domainFluidSdf(ctx))]
    if ctx.param('wallRepresentation') == 'particles':
        regions.append(boundaryRegion(ctx, shapeSdf('circle', radius), kind=BCType.noSlip))
    return buildRegionSystem(ctx, regions, solidSdfs=[cut])


def initialConditions(ctx, system):
    setupTimestep(ctx, system)
    if ctx.param('wallRepresentation') == 'elements':
        disc = ('circle', ctx.param('radius'), (0., 0.))
        system.state = attachElementObstacles(system.state, [disc], wallKind=BCType.noSlip)
    else:
        from ...rigidBody import attachRigidBodies
        system.state = attachRigidBodies(system.state, ctx.config.regions)


def diagnostics(ctx, system):
    state = system.state
    domain = ctx.config.domain
    fluid = state.kinds == 0
    mass = torch.where(fluid, state.masses, 0.)
    momentum = state.velocities * mass[:, None]
    speed = (momentum / state.densities[:, None]).sum(0) / ctx.spec.L**2
    local = periodic_difference(state.positions, (domain.min + domain.max) / 2, domain.periodic, domain.max - domain.min)
    gap = torch.linalg.vector_norm(local, dim=1) - ctx.param('radius')
    values = torch.stack((mass.sum(), momentum[:, 0].sum(), speed[0], speed[1],
                          gap.masked_fill(~fluid, torch.inf).min(), ((gap < 0) & fluid).sum(),
                          torch.linalg.vector_norm(state.velocities, dim=1).masked_fill(~fluid, 0.).max()))
    return dict(zip(('fluidMass', 'momentumX', 'superficialU', 'superficialV',
                     'minClearance', 'centresInDisc', 'maxVelocity'), values.tolist(), strict=True))


setupPlot, updatePlot = particlePlot(VELOCITY_DENSITY_FIELDS)

stokesArrayCase = registerCase(Case(
    name='stokesArray', scheme='deltaSPH', supportedSchemes=('deltaSPH', 'DualSPHysics'),
    description='Flow through a periodic square array of stationary no-slip cylinders.',
    configureScheme=configureScheme, buildSystem=buildSystem, initialConditions=initialConditions,
    diagnostics=diagnostics, setupPlot=setupPlot, updatePlot=updatePlot, extraData=paramExtraData,
    defaults=dict(WEAKLY_COMPRESSIBLE_DEFAULTS, caseName='stokesArray', nx=48, L=1., tLimit=40.,
                  kernel='Wendland2', integrationScheme='symplecticEuler', adaptiveDt=False),
    params=dict(WEAKLY_COMPRESSIBLE_PARAMS, radius=.2, acceleration=.03, soundSpeed=10.,
                inviscid=False, nu=.0185, wallRepresentation='particles'),
    parameterDefinitions={
        **WEAKLY_COMPRESSIBLE_PARAMETERS,
        'radius': Parameter('number', 'Cylinder radius.', 'obstacle', units='length', exclusiveMinimum=0),
        'acceleration': Parameter('number', 'Streamwise body acceleration.', 'forcing', units='acceleration'),
        'soundSpeed': Parameter('number', 'Sound speed.', 'fluid', units='velocity', exclusiveMinimum=0),
        'wallRepresentation': Parameter('string', 'Cylinder wall representation.', 'obstacle',
                                        choices=('particles', 'elements')),
    },
))


if __name__ == '__main__':
    caseMain(stokesArrayCase)
