"""Work from legacy force callbacks in the fixed-mass compressible schemes."""

import pytest
import torch

from warpSPH.cases.compressible.common import COMPRESSIBLE_DEFAULTS, COMPRESSIBLE_PARAMS, configureCompressible
from warpSPH.configurations.moduleConfigurations.boundaryConditions import BoundaryCondition, BoundaryConditionType
from warpSPH.modules.eos import refreshEOS
from warpSPH.runner import Case, CaseSpec, prepareContext, run
from warpSPH.sample.compressible import setupBasicCompressibleInitialState
from warpSPHCore.type_config import get_torch_precision


SCHEMES = ('Monaghan', 'GSPH', 'InutsukaGSPH')
INITIAL_VELOCITY = (0.25, -0.125)
ACCELERATION = (0.5, -0.75)
INTERNAL_ENERGY = 2.0


def _uniformGas(scheme, *, masked=False):
    def buildSystem(ctx):
        system = setupBasicCompressibleInitialState(
            ctx.spec.nx, ctx.config, ctx.schemeConfig, ctx.SimulationState, ctx.SimulationSystem,
        )
        particles = system.state
        particles.velocities[:] = particles.positions.new_tensor(INITIAL_VELOCITY)
        particles.internalEnergies.fill_(INTERNAL_ENERGY)
        refreshEOS(particles, ctx.schemeConfig)
        particles.totalEnergies = particles.masses * (
            particles.internalEnergies + 0.5 * particles.velocities.square().sum(-1)
        )

        def forceRegion(x):
            distance = x[:, 0] if masked else -torch.ones_like(x[:, 0])
            return distance, torch.zeros_like(x)

        def force(state, config, schemeConfig, x, distance, normal, t, dt):
            return state.masses[:, None] * x.new_tensor(ACCELERATION)

        ctx.schemeConfig.boundaryConditions.append(BoundaryCondition(
            type=BoundaryConditionType.dynamic, sdf=forceRegion, forcingFunctions=[force],
        ))
        if masked:
            # Exercise the existing precedence of an explicit energy-rate override
            # on rows that also receive forcing.
            def prescribedRegion(x):
                return x[:, 0] + 0.25, torch.zeros_like(x)

            def prescribedEnergyRate(state, config, schemeConfig, x, distance, normal, t, dt):
                return state.masses * 0.5

            def prescribedAcceleration(state, config, schemeConfig, x, distance, normal, t, dt):
                return torch.zeros_like(x)

            ctx.schemeConfig.boundaryConditions.append(BoundaryCondition(
                type=BoundaryConditionType.dynamic, sdf=prescribedRegion,
                updateFunctions={'dEdt': prescribedEnergyRate, 'dvdt': prescribedAcceleration},
            ))
        return system

    return Case(
        name='periodicExternalWork', scheme=scheme, buildSystem=buildSystem,
        configureScheme=configureCompressible,
        defaults=dict(COMPRESSIBLE_DEFAULTS, L=1.0, nx=12, dim=2),
        params=dict(COMPRESSIBLE_PARAMS, gamma=1.4),
    )


@pytest.mark.parametrize('scheme', SCHEMES)
def test_uniform_body_force_updates_accepted_energy(scheme):
    # The midpoint rule integrates the linear-in-time power exactly. Left-end
    # power alone would miss the quadratic kinetic contribution.
    dt = 1.0 / 128.0
    nSteps = 4
    case = _uniformGas(scheme)
    precision = str(get_torch_precision()).removeprefix('torch.')
    result = run(case, dt=dt, adaptiveDt=False, integrationScheme='rungeKutta2',
                 nSteps=nSteps, precision=precision, quiet=True, progress=True)
    assert result.nSteps == nSteps and not result.diverged
    s = result.state.state
    velocity = s.velocities.new_tensor(INITIAL_VELOCITY)
    acceleration = s.velocities.new_tensor(ACCELERATION)
    t = nSteps * dt
    expectedVelocity = velocity + t * acceleration
    expectedSpecificEnergy = (
        INTERNAL_ENERGY + 0.5 * velocity.square().sum()
        + t * (velocity * acceleration).sum() + 0.5 * t**2 * acceleration.square().sum()
    )
    tol = 64 * torch.finfo(s.velocities.dtype).eps
    torch.testing.assert_close(s.velocities, expectedVelocity.expand_as(s.velocities), rtol=0, atol=tol)
    torch.testing.assert_close(s.internalEnergies, torch.full_like(s.internalEnergies, INTERNAL_ENERGY), rtol=0, atol=tol)
    torch.testing.assert_close(s.totalEnergies / s.masses,
                               expectedSpecificEnergy.expand_as(s.masses), rtol=0, atol=tol)


def _preparedSystem(scheme, *, masked):
    case = _uniformGas(scheme, masked=masked)
    spec = CaseSpec(caseName=case.name, scheme=scheme, params=case.params,
                    precision=str(get_torch_precision()).removeprefix('torch.')).merged(**case.defaults)
    ctx = prepareContext(case, spec)
    return ctx, case.buildSystem(ctx)


@pytest.mark.parametrize('scheme', SCHEMES)
def test_stage_energy_respects_force_mask_and_explicit_override(scheme):
    ctx, system = _preparedSystem(scheme, masked=True)
    update, _, stage = ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)

    x = stage.positions[:, 0]
    forced = (-0.25 <= x) & (x < 0.0)
    unforced = x >= 0.0
    prescribed = x < -0.25
    assert forced.any() and unforced.any() and prescribed.any()
    power = sum(velocity * acceleration for velocity, acceleration in zip(INITIAL_VELOCITY, ACCELERATION))
    specificRate = update.dEdt / stage.masses
    # Hydro rates are zero in the uniform initial state up to lattice roundoff.
    tol = 256 * torch.finfo(stage.positions.dtype).eps
    torch.testing.assert_close(specificRate[forced], torch.full_like(specificRate[forced], power), rtol=0, atol=tol)
    torch.testing.assert_close(specificRate[unforced], torch.zeros_like(specificRate[unforced]), rtol=0, atol=tol)
    torch.testing.assert_close(specificRate[prescribed], torch.full_like(specificRate[prescribed], 0.5), rtol=0, atol=0.0)


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('masked', [False, True], ids=['no-override', 'acceleration-override'])
def test_stage_energy_backward(scheme, masked):
    ctx, system = _preparedSystem(scheme, masked=masked)
    velocities = system.state.velocities.requires_grad_()
    update, _, stage = ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)

    # A uniform velocity perturbation leaves the hydro rates unchanged. The
    # energy derivative sees the imposed force on rows without a rate override.
    x = stage.positions[:, 0]
    (gradient,) = torch.autograd.grad(update.dEdt.sum(), velocities)
    masses = stage.masses
    if masked:
        masses = masses[(-0.25 <= x) & (x < 0.0)]
    expected = masses.sum() * velocities.new_tensor(ACCELERATION)
    tol = 256 * torch.finfo(velocities.dtype).eps
    torch.testing.assert_close(gradient.sum(0), expected, rtol=0, atol=tol)
