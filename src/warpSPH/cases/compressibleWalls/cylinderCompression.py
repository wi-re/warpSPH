"""Shock-free axial compression in a constant-area cylinder, with unit area.

The left piston advances at constant speed w and the right end b is fixed.
The gas fits both walls from the start: u(x,t) = w (b - x) / L(t), with
L(t) = L(0) - w t. Each gas parcel keeps its velocity and its fractional
distance to the fixed end. The pressure is uniform and the ideal gas is
isentropic, so rho/rho0 = L(0)/L(t) and p/p0 = (L(0)/L(t))**gamma.

The gas momentum and kinetic energy are constant. Equal and opposite end
forces cancel, and piston work increases only the thermal energy. The exact
work is p0 L(0) [(L(0)/L(t))**(gamma-1) - 1] / (gamma-1) per unit area.
The default stroke halves the gas length before the chamber closes.
"""

import math

import torch

from ...caseUtils.compressible.materialValidation import hostScalars
from ...modules import idealGasEOS
from ...runner import Case, Parameter, RunContext, caseMain, registerCase
from ..common.plotting import Field, particlePlot
from ..compressible.common import (
    COMPRESSIBLE_DEFAULTS,
    COMPRESSIBLE_PARAMS,
    compressibleTimestep,
    configureCompressible,
    paramExtraData,
)
from ..compressible.twoGasSod import plotView
from .common import REFLECTED_SCHEMES, WALL_PARAMS, buildWalledSystem, fluidEnergies


def _endpoints(ctx: RunContext, t: float) -> tuple[float, float]:
    wall_thickness = ctx.param('wallLayers') * (ctx.spec.L / ctx.spec.nx)
    right = 0.5 * ctx.spec.L - wall_thickness
    return -right + ctx.param('pistonSpeed') * t, right


def _exactState(ctx: RunContext, t: float) -> tuple[float, float, float]:
    left, right = _endpoints(ctx, t)
    length = right - left
    length0 = 2 * right
    compression = length0 / length
    gamma = ctx.param('gamma')
    rho0, p0 = ctx.param('rho0'), ctx.param('p0')
    work = p0 * length0 * math.expm1((gamma - 1) * math.log(compression)) / (gamma - 1)
    return rho0 * compression, p0 * compression ** gamma, work


def buildSystem(ctx: RunContext):
    if ctx.spec.dim != 1 or ctx.spec.periodic:
        raise ValueError('Cylinder compression requires a nonperiodic 1D domain')
    if not 1 <= ctx.param('wallLayers') < ctx.spec.nx / 2:
        raise ValueError('Cylinder compression requires two walls and a nonempty gas column')
    rho0, p0 = ctx.param('rho0'), ctx.param('p0')
    speed, gamma = ctx.param('pistonSpeed'), ctx.param('gamma')
    if not all(math.isfinite(value) for value in (rho0, p0, speed, gamma)):
        raise ValueError('Cylinder compression requires finite initial states and piston speed')
    if rho0 <= 0 or p0 <= 0 or gamma <= 1 or speed <= 0:
        raise ValueError('Cylinder compression requires positive density, pressure and piston speed and gamma > 1')
    left, right = _endpoints(ctx, 0.0)
    if ctx.spec.tLimit is None or not 0 < ctx.spec.tLimit < (right - left) / speed:
        raise ValueError('The cylinder compression tLimit must be positive and end before chamber closure')

    def initialState(x):
        velocity = speed * (right - x) / (right - left)
        return torch.full_like(x, rho0), torch.full_like(x, p0), velocity

    return buildWalledSystem(ctx, initialState, wallVelocity=(speed, 0.0))


def diagnostics(ctx: RunContext, state) -> dict[str, float]:
    t = ctx.readTime(state)
    left, right = _endpoints(ctx, t)
    rho, pressure, work = _exactState(ctx, t)
    s = state.state
    gas = s.kinds == 0
    x = s.positions[gas, 0]
    velocity = s.velocities[gas, 0]
    mass = s.masses[gas]
    expected_velocity = ctx.param('pistonSpeed') * (right - x) / (right - left)
    gap = torch.minimum(x - left, right - x)
    momentum = (mass * velocity).sum()
    energies = fluidEnergies(s)
    initial_total, initial_kinetic, initial_momentum = ctx.scratch.setdefault(
        'compressionBudgets', (energies['totalEnergy'], energies['kineticEnergy'], momentum))
    gamma = ctx.param('gamma')
    if ctx.scheme.name == 'PESPH':
        # PESPH refreshes its pressure-volume state at the accepted position.
        gas_pressure, entropy = s.pressures[gas], s.entropies[gas]
    else:
        # The pressure buffer can still describe the preceding RHS stage.
        entropy, _, gas_pressure, _ = idealGasEOS(
            A=None, u=s.internalEnergies[gas], P=None, rho=s.densities[gas], gamma=gamma)
    entropy0 = ctx.param('p0') / ctx.param('rho0') ** gamma
    out = dict(
        energies,
        gasMass=mass.sum(),
        momentum=momentum,
        momentumChange=momentum - initial_momentum,
        energyWorkError=energies['totalEnergy'] - initial_total - work,
        kineticEnergyChange=energies['kineticEnergy'] - initial_kinetic,
        densityRmsError=(s.densities[gas] - rho).square().mean().sqrt(),
        pressureRmsError=(gas_pressure - pressure).square().mean().sqrt(),
        velocityRmsError=(velocity - expected_velocity).square().mean().sqrt(),
        meanEntropyChange=(mass * (entropy - entropy0)).sum() / mass.sum(),
        pistonGap=(x - left).min(),
        endGap=(right - x).min(),
        penetrating=(gap < 0).sum().to(x.dtype),
    )
    return dict(hostScalars(out), chamberLength=right - left, exactDensity=rho,
                exactPressure=pressure, exactPistonWork=work)


_setup_strip, _update_strip = particlePlot([
    Field('densities', 'Density', vMin=0.0),
    Field('pressures', 'Pressure', vMin=0.0),
    Field('velocities', 'Axial velocity', mapping='x'),
], figsize=(12, 3))


def setupPlot(ctx, system):
    return _setup_strip(*plotView(ctx, system))


def updatePlot(ctx, system, handle, step):
    view_ctx, view = plotView(ctx, system)
    _update_strip(view_ctx, view, handle, step)


setupPlot.usesWarp = updatePlot.usesWarp = False


cylinderCompressionCase = registerCase(Case(
    name='cylinderCompression',
    scheme='CRKSPH',
    description='Shock-free axial piston compression of ideal gas in a unit-area cylinder (1D).',
    buildSystem=buildSystem,
    configureScheme=configureCompressible,
    diagnostics=diagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=paramExtraData,
    timestep=compressibleTimestep,
    extraFields=('internalEnergies', 'supports'),
    defaults=dict(
        COMPRESSIBLE_DEFAULTS,
        dim=1,
        nx=128,
        L=2.0,
        periodic=False,
        tLimit=2.0,
        plotBackend='vispy',
        plotInterval=25,
        storeInterval=100,
    ),
    params=dict(
        COMPRESSIBLE_PARAMS,
        gamma=1.4,
        p0=1.0,
        pistonSpeed=0.375,
        wallRepresentation='sampled',
        **WALL_PARAMS,
    ),
    parameterDefinitions={
        'wallRepresentation': Parameter('string', 'Gas wall representation.', 'wall',
                                        choices=('sampled', 'reflected')),
    },
    simulationParameters={
        'dim': Parameter('integer', 'Axial compression uses a line domain.', choices=(1,)),
        'periodic': Parameter('boolean', 'The chamber has two ends.', choices=(False,)),
    },
    supportedSchemes=REFLECTED_SCHEMES,
))


if __name__ == '__main__':
    caseMain(cylinderCompressionCase)
