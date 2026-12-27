"""NDSPMHD v2.1 artificial resistivity sources and coupled stage updates."""

from copy import copy
from dataclasses import replace

import pytest
import torch
from warpSPHIntegrators import get_scheme

from test_spmhd_rates import _assert, _config, _pair, _pairGeometry, device
from test_spmhd_leapfrog import makeFixture, systemFor
from warpSPH.modules.spmhd.rates import launchRates
from warpSPH.systems.spmhd import SPMHDUpdate


def _evaluate(state, config, neighbors, densityRate):
    update = SPMHDUpdate.allocate(state)
    update.drhodt.copy_(densityRate)
    launchRates(state, config, neighbors, update)
    return update


@pytest.mark.parametrize('dim,imhd', [(1, 11), (2, 1)])
@pytest.mark.parametrize('mode', [0, 1, 2, 3])
@pytest.mark.parametrize('magneticJump', ['transverse', 'longitudinal', 'zero'])
def test_release_resistivity_source(device, dim, imhd, mode, magneticJump):
    config = _config(dim, imhd=imhd, imagforce=2, iavlimB=mode)
    state, neighbors = _pair(device, config)
    pair = copy(state)
    if dim == 2:
        # The pair straddles both periodic seams. Unwrap it for the oracle.
        state.positions = state.positions.new_tensor([[.95, .97], [-.96, -.91]])
        pair.positions = state.positions.clone()
        pair.positions[1] += 2.
    normal, gradient = _pairGeometry(pair, config, neighbors)
    physical = state.field.new_tensor([[.6, .2, .1], [.6, .2, .1]])
    if magneticJump == 'transverse':
        physical[0, 2] += .8
    elif magneticJump == 'longitudinal':
        physical[0] += .8 * normal
    rho = state.densities
    state.field = physical / rho[:, None] if imhd == 1 else physical

    densityRate = rho.new_tensor([.27, -.34])
    result = _evaluate(state, config, neighbors, densityRate)
    if mode == 0:
        _assert(result.dalphaBdt, torch.zeros_like(rho))
    else:
        pairWeight = state.masses.flip(0) / rho * gradient.mean()
        # Pure transverse and pure longitudinal jumps isolate the curl and
        # divergence terms. Unequal rho, h and Omega expose their normalization.
        strength = {'transverse': .8, 'longitudinal': 8., 'zero': 0.}[magneticJump]
        source = strength * pairWeight.abs() / rho.sqrt()
        if mode == 2:
            source *= 2. - state.resistivity
        elif mode == 3:
            source = (source * (densityRate / rho).clamp_min(0.) * (2. - state.resistivity)).sqrt()
        speed = (config.gamma * (config.gamma - 1.) * state.internalEnergies
                 + physical.square().sum(1) / rho).sqrt()
        decay = config.avdecayconst * speed / state.smoothingLengths
        _assert(result.dalphaBdt, (config.alphaBMin - state.resistivity) * decay + source)


def test_compression_weight_resolves_small_positive_rates(device):
    config = _config(iavlimB=3, alphaBMin=0.)
    state, neighbors = _pair(device, config)
    state.resistivity.zero_()
    small = torch.finfo(state.densities.dtype).eps ** 2
    compression = state.densities.new_tensor([small, -small])
    coarse = _evaluate(state, config, neighbors, compression).dalphaBdt
    finer = _evaluate(state, config, neighbors, compression / 4.).dalphaBdt
    assert coarse[0] > 0. and finer[0] > 0.
    assert coarse[1] == finer[1] == 0.
    _assert(coarse[0] / finer[0], coarse.new_tensor(2.))


@pytest.mark.parametrize('imhd', [1, 11])
@pytest.mark.parametrize('mode', [1, 2, 3])
def test_switched_coefficients_use_shared_pair_dissipation(device, imhd, mode):
    config = _config(imhd=imhd, iavlimB=mode, alphaUMin=0.)
    state, neighbors = _pair(device, config)
    state.viscosity.zero_()
    densityRate = torch.zeros_like(state.densities)
    switched = _evaluate(state, config, neighbors, densityRate)
    fixed = _evaluate(state, replace(config, iavlimB=0, alphaBMin=state.resistivity.mean().item()),
                      neighbors, densityRate)
    noResistivity = _evaluate(state, replace(config, iavlimB=0, alphaBMin=0.), neighbors, densityRate)
    _assert(switched.dbdt, fixed.dbdt)
    _assert(switched.dudt, fixed.dudt)
    _assert(switched.dtAV, fixed.dtAV)
    assert (switched.dtAV < noResistivity.dtAV).all()

    heat = switched.dudt - noResistivity.dudt
    assert (heat > 0.).all()
    rho = state.densities[:, None]
    physical = state.field * rho if imhd == 1 else state.field
    fieldRate = switched.dbdt - noResistivity.dbdt
    ratePerDensity = fieldRate if imhd == 1 else fieldRate / rho
    magneticWork = (state.masses[:, None] * physical * ratePerDensity).sum()
    _assert((state.masses * heat).sum() + magneticWork, heat.new_zeros(()))


@pytest.mark.parametrize('mode', [1, 2, 3])
def test_resistivity_uses_capped_predictor_and_trapezoidal_corrector(device, mode):
    state, rates, config = makeFixture(device)
    config = replace(config, iavlimB=mode)
    dt = .125
    system = systemFor(state, rates, config, dt)
    initial = state.resistivity.new_tensor([.9, .04])
    state.resistivity.copy_(initial)
    rates.dalphaBdt.copy_(initial.new_tensor([1.6, -.25]))
    endRates = SPMHDUpdate.allocate(state)
    for name in ('dvdt', 'dbdt', 'dudt', 'dphidt', 'dhdt', 'dalphadt'):
        getattr(endRates, name).zero_()
    endRates.dalphaBdt.copy_(initial.new_tensor([-.8, -.5]))

    def endpoint(stage, halfDt, *, schemeConfig, borrowStageFields):
        assert halfDt == dt / 2
        _assert(stage.state.resistivity, (initial + dt * rates.dalphaBdt).clamp_max(1.))
        _assert(state.resistivity, initial)
        return endRates, None, stage.state

    result = get_scheme('leapFrog').function(
        system, system.dt, endpoint, schemeConfig=config, borrowStageFields=True,
        priorStep=system.priorStep(config),
    )
    expected = (initial + .5 * dt * (rates.dalphaBdt + endRates.dalphaBdt)).clamp_max(1.)
    accepted = result.state.state.resistivity
    _assert(accepted, expected)
    assert accepted[1] < 0.
    _assert(state.resistivity, initial)
