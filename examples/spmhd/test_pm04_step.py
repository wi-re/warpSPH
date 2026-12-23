"""Static checks for the Paper I state, midpoint history, and Courant limit."""

from dataclasses import replace
import math

import pytest
import torch
from warpSPHCore import KernelFunctions, SupportScheme, get_torch_precision
from warpSPHCore.radiusSearch.verlet import verletStaleFlag

from warpSPH.configurations.simulationConfig import buildConfig
from warpSPH.modules.spmhd import pm04 as pairs
from warpSPH.modules.timestep.pm04 import timestepLimit
from warpSPH.schemes.experimental.pm04 import pm04Step
from warpSPH.systems.pm04 import GAMMA, MU, PM04State, PM04System, thermalEnergy
from warpSPH.utils.domain import buildDomainDescription


def stateFixture(n=4):
    dtype = get_torch_precision()
    domain = buildDomainDescription(1., 1, False, 'cpu', dtype)
    config, _ = buildConfig(nx=n, dx=0.1, n_h=3., dim=1, domain=domain, device=torch.device('cpu'),
                            dtype=dtype, verletScale=1.2, kernel=KernelFunctions.CubicSpline,
                            supportMode=SupportScheme.KernelMeanSymmetric, cflFactor=0.8)
    positions = torch.linspace(-0.15, 0.15, n, dtype=dtype)[:, None]
    velocities = positions * positions.new_tensor([-0.25, 0.1, 0.2])
    densities = torch.linspace(0.8, 1.2, n, dtype=dtype)
    support = torch.linspace(0.17, 0.21, n, dtype=dtype)
    specificThermal = torch.linspace(1., 1.2, n, dtype=dtype)
    field = torch.stack((torch.full_like(densities, 0.75), densities * 0.3, densities * -0.2), dim=1)
    ids = torch.arange(n, dtype=torch.int32)
    state = PM04State(
        positions=positions, velocities=velocities, densities=densities, supports=support,
        masses=torch.full_like(densities, 0.1), kinds=torch.zeros_like(ids), materials=torch.zeros_like(ids),
        UIDs=ids, UIDcounter=n,
        specificTotalEnergies=specificThermal + 0.5 * velocities.square().sum(1) + field.square().sum(1) / (2 * MU * densities),
        magneticField=field, dissipation=torch.full_like(densities, 0.05), fixed=(ids == 0) | (ids == n - 1))
    return PM04System(state=state, domain=domain), config, specificThermal


def syntheticPairRates(state):
    return pairs.PM04Pairs(
        densityRate=0.4 + 0.1 * state.velocities[:, 0],
        acceleration=1. + state.velocities,
        fieldRate=state.magneticField + state.positions.new_tensor((5., 2., -1.)),
        totalEnergyRate=0.25 * state.specificTotalEnergies,
        alphaRate=0.3 - 0.1 * state.dissipation,
        maxSignalRate=state.supports.reciprocal(),
    )


def stageValues(initial, evaluation, halfDt, *, correct):
    pairRates = syntheticPairRates(evaluation)
    rates = dict(positions=evaluation.velocities[:, :1], velocities=pairRates.acceleration,
                 densities=pairRates.densityRate,
                 supports=-evaluation.supports * pairRates.densityRate / evaluation.densities,
                 specificTotalEnergies=pairRates.totalEnergyRate,
                 magneticField=pairRates.fieldRate.clone(), dissipation=pairRates.alphaRate)
    rates['magneticField'][:, 0] = 0.
    result = {}
    for name, rate in rates.items():
        base = getattr(initial, name)
        active = ~initial.fixed
        # Algebraically equivalent to eqs. (55), (57), (58).
        new = base.clone()
        new[active] += (2 * halfDt if correct else halfDt) * rate[active]
        result[name] = new
    return result


def test_pm04_recovers_specific_thermal_energy():
    system, _, exact = stateFixture()
    torch.testing.assert_close(thermalEnergy(system.state), exact)


def test_pm04_previous_midpoint_bootstrap_and_corrector(monkeypatch):
    system, config, _ = stateFixture()
    initial = system.state
    calls = []

    def measure(state, _config, adjacency, *, returnTensileWork=False):
        assert adjacency is not None and returnTensileWork
        calls.append(state)
        return syntheticPairRates(state), state.specificTotalEnergies.square()

    monkeypatch.setattr(pairs, 'pm04Pairs', measure)
    dt = 0.01
    first = pm04Step(system, dt, config)

    assert first.t == dt
    assert len(calls) == 2 and calls[0] is initial
    for key, expected in stageValues(initial, initial, dt / 2, correct=False).items():
        torch.testing.assert_close(getattr(calls[1], key), expected)
    for key, expected in stageValues(initial, calls[1], dt / 2, correct=True).items():
        torch.testing.assert_close(getattr(first.state, key), expected)

    firstMidpoint = calls[1]
    nextDt = 0.007
    accepted = pm04Step(first, nextDt, config)
    assert accepted.t == dt + nextDt
    assert len(calls) == 3
    for key, expected in stageValues(first.state, firstMidpoint, nextDt / 2, correct=False).items():
        torch.testing.assert_close(getattr(calls[-1], key), expected)
    for key, expected in stageValues(first.state, calls[-1], nextDt / 2, correct=True).items():
        actual = getattr(accepted.state, key)
        torch.testing.assert_close(actual, expected)
        assert torch.equal(actual[initial.fixed], getattr(initial, key)[initial.fixed])
    assert torch.equal(accepted.state.magneticField[:, 0], initial.magneticField[:, 0])
    work = torch.where(initial.fixed, 0., calls[-1].specificTotalEnergies.square())
    assert torch.equal(accepted.midpointDerivative.tensileWorkRate, work)
    assert not verletStaleFlag(accepted.state.positions, accepted.state.supports, accepted.adjacency,
                              config.domain, config.verletScale, SupportScheme.KernelMeanSymmetric)


@pytest.mark.parametrize('receding', [False, True])
def test_pm04_courant_limit_on_live_unequal_support_pair(receding):
    system, config, _ = stateFixture(n=2)
    s = system.state
    # The separation is outside the first support and inside the second.
    positions = s.positions.new_tensor([[-0.08], [0.08]])
    supports = s.supports.new_tensor([0.12, 0.18])
    velocities = s.velocities.new_tensor([[0.3, 0., 0.], [-0.3, 0., 0.]])
    if receding:
        velocities = -velocities
    densities = torch.ones_like(s.densities)
    thermal = s.specificTotalEnergies.new_tensor([1., 0.25])
    state = replace(s, positions=positions, supports=supports, velocities=velocities, densities=densities,
                    specificTotalEnergies=thermal + 0.5 * velocities.square().sum(1),
                    magneticField=torch.zeros_like(s.magneticField), fixed=torch.zeros_like(s.fixed))
    system = replace(system, state=state)
    actual = timestepLimit(system, config)
    meanH = 0.5 * (0.12 + 0.18) / 2
    expected = 0.8 * meanH / (math.sqrt(GAMMA) + math.sqrt(GAMMA / 4) + 0.6)
    torch.testing.assert_close(actual, positions.new_tensor(expected))
    assert system.midpointDerivative is None
