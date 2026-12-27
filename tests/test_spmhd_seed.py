"""CPU fixtures for the periodic Phantom divergence seed and its cleaning modes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from warpSPH.configurations.spmhdPresets import VOLUME, configuration, settings
from test_spmhd_rates import _pairDomain
from warpSPH.modules.spmhd.neighbors import makeKernelTable
from warpSPH.modules.spmhd.rates import launchRates
from warpSPH.modules.timestep.spmhd import DECISION_FIELDS, SPMHDTimestep
from warpSPH.sample.spmhd_phantom import phantomWaveResolution, samplePhantomWave
from warpSPH.systems.spmhd import SPMHDSystem, SPMHDUpdate
from warpSPHCore import adjacencyData
from warpSPHCore.type_config import index_t, offset_t


@pytest.mark.parametrize('nx', [16, 32])
def test_seed_primitive_state_on_alfven_lattice(nx):
    wp.init()
    name = f'seed{nx}'
    config = configuration(name)
    assert name in VOLUME
    assert phantomWaveResolution(name) == nx
    assert config.periodic == (True, True, True)
    assert (config.hfact, config.tolh, config.courantFactor) == (1., 1.e-4, .3)
    assert (config.endTime, config.outputInterval) == (3., .15)
    assert (config.alphaMax, config.alphaMin, config.alphaUMin, config.alphaBMin, config.beta) == (0.,) * 5
    sampled = samplePhantomWave(config, 'cpu')
    alfven = samplePhantomWave(configuration(f'alfven{nx}'), 'cpu')
    assert torch.equal(sampled.positions, alfven.positions)
    assert torch.equal(sampled.masses, alfven.masses)
    assert torch.equal(sampled.smoothingLengths, alfven.smoothingLengths)
    assert torch.equal(sampled.supports, alfven.supports)
    assert torch.all(sampled.densities == 1.)
    torch.testing.assert_close(sampled.internalEnergies, torch.full_like(sampled.densities, .6 / (5./3. - 1.)))
    expected = sampled.velocities.new_tensor([0., 0., .1]).expand_as(sampled.velocities)
    torch.testing.assert_close(sampled.velocities, expected)
    phase = (2. * 3.1415926536 / 3.) * (sampled.positions[:, 0] - config.xmin[0])
    torch.testing.assert_close(sampled.field[:, 0], 1.e-4 * torch.sin(phase), atol=1.e-11, rtol=1.e-6)
    assert torch.count_nonzero(sampled.field[:, 1:]) == torch.count_nonzero(sampled.cleaning) == 0


def test_seed_modes_keep_existing_volume_restrictions():
    for sigma, inputDecay in [(None, 0.), (0., 0.), (1., 1.)]:
        config = configuration('seed16', sigma)
        assert config.cleanSigma == sigma
        assert settings('seed16', config)['config']['psidecayfact'] == inputDecay

    with pytest.raises(ValueError):
        configuration('seed16', -.1)
    with pytest.raises(ValueError):
        configuration('alfven16', 0.)
    with pytest.raises(ValueError):
        replace(configuration('alfven16'), cleanSigma=None)
    with pytest.raises(ValueError):
        replace(configuration('alfven16'), psidecayfact=0.)


def test_seed_modes_activate_both_conjugate_terms_and_the_clock():
    wp.init()
    config = configuration('seed16')
    sampled = samplePhantomWave(config, 'cpu')
    state = SimpleNamespace(**{name: getattr(sampled, name)[:2].clone() for name in
                              ('positions', 'velocities', 'field', 'densities', 'masses',
                               'smoothingLengths', 'omega', 'internalEnergies', 'viscosity',
                               'resistivity', 'cleaning', 'kinds')})
    state.cleaning[:] = state.cleaning.new_tensor([1.e-4, 2.e-4])
    csr = adjacencyData()
    csr.neighborList = wp.array([1, 0], dtype=index_t, device='cpu')
    csr.neighborOffsets = wp.array([0, 1], dtype=offset_t, device='cpu')
    csr.numNeighbors = wp.array([1, 1], dtype=wp.int32, device='cpu')
    neighbors = SimpleNamespace(adjacency=csr, domain=_pairDomain(config),
                                table=makeKernelTable(config.dim, config.ikernel, 'cpu'))

    def evaluate(sigma):
        config = configuration('seed16', sigma)
        rates = SPMHDUpdate.allocate(state)
        rates.drhodt.zero_()
        launchRates(state, config, neighbors, rates)
        scalar = state.densities.new_zeros(1)
        integer = state.kinds.new_zeros(1)
        system = SPMHDSystem(state=state, rates=rates, t=scalar.clone(), dt=scalar.clone(),
                             lastDt=scalar.clone(), step=integer.clone(), outputIndex=integer.clone(),
                             outputDue=integer.clone(), finished=integer.clone(), running=integer.clone(),
                             decision=state.densities.new_empty(len(DECISION_FIELDS)))
        SPMHDTimestep(system, config).evaluate()
        return rates, system.dt.item()

    off, offDt = evaluate(None)
    wave, waveDt = evaluate(0.)
    damped, dampedDt = evaluate(1.)
    speed = (config.gamma * (config.gamma - 1.) * state.internalEnergies
             + state.field.square().sum(dim=1)).sqrt()
    h = state.smoothingLengths
    epsilon = torch.finfo(h.dtype).eps
    assert torch.count_nonzero(off.dphidt) == torch.count_nonzero(off.cleaningGradient) == 0
    assert torch.all(off.dtClean > config.outputInterval)
    assert torch.count_nonzero(wave.cleaningGradient) > 0
    assert torch.count_nonzero(wave.dphidt) == 2
    torch.testing.assert_close(wave.dbdt - off.dbdt, wave.cleaningGradient)
    torch.testing.assert_close(damped.dbdt, wave.dbdt)
    torch.testing.assert_close(wave.dphidt, -speed * wave.cleaningDivergence)
    torch.testing.assert_close(damped.dphidt - wave.dphidt, -speed * state.cleaning / h)
    torch.testing.assert_close(wave.dtClean, .5 * h / (speed + epsilon))
    assert torch.count_nonzero(wave.cleaningDamping) == 0
    assert torch.all(damped.cleaningDamping > 0.)
    assert waveDt == dampedDt == pytest.approx(config.courantFactor * wave.dtClean.min().item())
    assert offDt == pytest.approx(config.courantFactor * off.dtCourant.min().item())
    assert offDt > waveDt
