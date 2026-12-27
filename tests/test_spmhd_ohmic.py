"""Reference controls and pairwise induction, heating, and clocks for Ohmic decay."""

from dataclasses import replace
import math

import pytest
import torch
import warp as wp

from warpSPH.configurations.spmhdPresets import configuration, settings
from test_spmhd_rates import _assert, _magnetic, _pair, _pairGeometry, _rates, device
from warpSPH.modules.eos.idealGas import idealGasPressure
from warpSPH.sample.spmhd import _samplePeriodic


def test_ohmic_deck_controls():
    off = configuration('ohmic32-off')
    wave = configuration('mstable')
    assert off == replace(wave, endTime=2., outputInterval=.1, ohmicEta=0.)
    assert configuration('ohmic16-low') == replace(off, psep=2.*off.psep, ohmicEta=.001)
    assert configuration('ohmic64-high-half') == replace(off, psep=.5*off.psep, ohmicEta=.003, courantFactor=.15)
    assert 'ohmicEta' not in settings('mstable', wave)['config']
    assert settings('ohmic32-off', off)['config']['ohmicEta'] == 0.


@pytest.mark.parametrize('changes', [
    {'ohmicEta': -.001}, {'ohmicEta': float('nan')}, {'case': 'morstang'}, {'fixedX': True},
    {'ikernel': 0}, {'ihvar': 2}, {'imhd': 11}, {'imagforce': 3}, {'equilibriumBeta': 1.},
    {'cleanSigma': .3}, {'idivbzero': 2}, {'iavlimB': 2}, {'alphaBMin': .1},
    {'iavlimu': 1}, {'alphaUMin': 1.},
])
def test_ohmic_validation_rejects_unsupported_controls(changes):
    off = configuration('ohmic32-off')
    with pytest.raises(ValueError, match='Ohmic decay requires'):
        replace(off, **changes)


def test_force_free_helix_primitives(device):
    wp.init()
    wave = configuration('mstable')
    control = configuration('ohmic32-off')
    enabled = configuration('ohmic32-high')
    ordinary = _samplePeriodic(wave, device)
    state = _samplePeriodic(control, device)
    diffusive = _samplePeriodic(enabled, device)
    assert torch.equal(state.positions, ordinary.positions)
    assert torch.count_nonzero(state.velocities) == 0
    assert torch.equal(state.field, diffusive.field)
    assert torch.equal(state.masses, ordinary.masses)
    assert torch.equal(state.densities, ordinary.densities)
    _assert(state.field, ordinary.velocities)
    x, y = state.positions.T
    pi = 3.1415926536
    c, s = math.cos(pi/6.), math.sin(pi/6.)
    theta = 2.*pi*(c*x+s*y)
    _assert(state.field[:, 2], .1*torch.cos(theta))
    _assert(state.field[:, 0]*c + state.field[:, 1]*s, torch.zeros_like(x))
    _assert(state.field.norm(dim=1), torch.full_like(x, .1))
    pressure = idealGasPressure(state.densities, state.internalEnergies, control.gamma)
    _assert(pressure, torch.full_like(x, .1))


@pytest.mark.parametrize('equalGradient', [True, False])
def test_ohmic_pair_heating_and_energy_balance(device, equalGradient):
    config = configuration('ohmic32-high')
    state, neighbors = _pair(device, config)
    if equalGradient:
        state.smoothingLengths.fill_(.14)
        state.omega.fill_(.98)
    base = _rates(state, replace(config, ohmicEta=0.), neighbors)
    actual = _rates(state, config, neighbors)

    _, gradient = _pairGeometry(state, config, neighbors)
    b = _magnetic(state, config)
    m, rho = state.masses, state.densities
    r = (state.positions[0]-state.positions[1]).norm()
    jump = b-b.flip(0)
    eta = config.ohmicEta
    deltaBOverRho = actual.dbdt-base.dbdt
    deltaU = actual.dudt-base.dudt
    weight = eta * m.flip(0) / (rho.prod()*r)
    _assert(deltaBOverRho, (2.*weight*gradient)[:, None]*jump)
    _assert(deltaU, -weight*gradient.mean()*jump[0].square().sum())
    assert deltaU.min() > 0.
    magneticPower = ((m[:, None]*b)*deltaBOverRho).sum()
    thermalPower = (m*deltaU).sum()
    assert magneticPower < 0.
    norm = b.square().sum(dim=1)
    defect = eta*m.prod()/(rho.prod()*r)*(gradient[0]-gradient[1])*(norm[0]-norm[1])
    _assert(magneticPower+thermalPower, defect)
    if equalGradient:
        assert defect == 0.
    else:
        assert defect.abs() > 1.e-4
    assert torch.equal(actual.dvdt, base.dvdt)
    assert torch.equal(actual.dtCourant, base.dtCourant)


def test_ohmic_release_force_clock(device):
    config = configuration('ohmic32-off')
    state, neighbors = _pair(device, config)
    baseline = _rates(state, config, neighbors)
    h = state.smoothingLengths
    # Set a diffusivity between the two acceleration-clock crossovers.
    crossover = (h/baseline.dtForce).square()
    assert crossover[0] != crossover[1]
    eta = crossover.mean().item()
    active = _rates(state, replace(config, ohmicEta=eta), neighbors)
    _assert(active.dtForce, torch.minimum(baseline.dtForce, h/math.sqrt(eta)))
    assert torch.count_nonzero(active.dtForce < baseline.dtForce) == 1
