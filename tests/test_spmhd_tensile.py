"""Focused fixtures for the NDSPMHD tensile force and planar controls."""

from dataclasses import replace
import math

import pytest
import torch
import warp as wp

from warpSPH.configurations.spmhdPresets import configuration, settings
from test_spmhd_rates import _assert, _config, _magnetic, _pair, _pairGeometry, _rates
from warpSPH.sample.spmhd import _samplePeriodic


def test_release_force_3_and_6_on_an_unequal_pair():
    config = _config(imhd=1, ikernel=3, ihvar=3, imagforce=3, alphaUMin=0., alphaBMin=0.)
    state, neighbors = _pair('cpu', config)
    state.velocities.zero_()
    force3 = _rates(state, config, neighbors)
    force6 = _rates(state, replace(config, imagforce=6), neighbors)

    normal, gradient = _pairGeometry(state, config, neighbors)
    b = _magnetic(state, config)
    rho, mass = state.densities, state.masses
    pressure = (config.gamma-1.) * rho * state.internalEnergies
    projection = b @ normal
    weights = gradient / rho.square()
    isotropic = -normal * ((pressure + .5*b.square().sum(dim=1)) * weights).sum()
    signs = b.new_tensor([1., -1.])
    crossed = (b * (gradient * projection.flip(0))[:, None]).sum(dim=0) / rho.prod()
    expected3 = (mass.flip(0) * signs)[:, None] * (isotropic + crossed)
    _assert(force3.dvdt, expected3)
    _assert((mass[:, None] * force3.dvdt).sum(dim=0), b.new_zeros(3))

    symmetric = (b * (weights * projection)[:, None]).sum(dim=0)
    subtraction = b * (weights * projection).sum()
    expected6 = (mass.flip(0) * signs)[:, None] * (isotropic + symmetric - subtraction)
    _assert(force6.dvdt, expected6)
    assert (mass[:, None] * force6.dvdt).sum(dim=0).norm() > 1.e-3
    assert torch.equal(force3.dbdt, force6.dbdt)
    assert torch.equal(force3.symmetricDivergence, force6.symmetricDivergence)


def test_archived_wave_controls_and_primitive_state():
    stable = configuration('mstable')
    unstable = configuration('munstable')
    assert stable.imagforce == 6 and stable.endTime == 5.
    assert unstable.imagforce == 3 and unstable.endTime == 3.
    assert replace(unstable, imagforce=6, endTime=5.) == stable
    record = settings('mstable', stable)
    assert record['deck'] == dict(name='mstable', psep=.036084375, end=5., interval=.1,
                                  courant=.3, cleaning=0)
    assert not {'equilibriumBeta', 'perturbed', 'alphaMax'} & record['config'].keys()

    wp.init()
    wave = _samplePeriodic(stable, 'cpu')
    same = _samplePeriodic(unstable, 'cpu')
    assert len(wave.positions) == 32 * 64
    for name in ('positions', 'velocities', 'field', 'densities', 'internalEnergies', 'smoothingLengths'):
        assert torch.equal(getattr(wave, name), getattr(same, name))
    radians = 30. * 3.1415926536 / 180.
    direction = wave.positions.new_tensor([math.cos(radians), math.sin(radians)])
    phase = (2.*3.1415926536) * (wave.positions @ direction)
    transverse = wave.positions.new_tensor([-math.sin(radians), math.cos(radians)])
    velocityXY = (.1 * torch.sin(phase))[:, None] * transverse
    _assert(wave.velocities[:, :2], velocityXY)
    _assert(wave.velocities[:, 2], .1 * torch.cos(phase))
    _assert(wave.field[:, :2], wave.velocities[:, :2] + direction)
    assert torch.equal(wave.field[:, 2], wave.velocities[:, 2])
    _assert((stable.gamma-1.) * wave.densities * wave.internalEnergies,
            torch.full_like(wave.densities, .1))


@pytest.mark.parametrize(('tag', 'beta', 'force'), [('01', .1, 3), ('1', 1., 6), ('10', 10., 3)])
def test_equilibrium_reuses_wave_lattice_and_perturbs_alternating_columns(tag, beta, force):
    config = configuration('mstable')
    wp.init()
    wave = _samplePeriodic(config, 'cpu')
    orderedConfig = configuration(f'eq{tag}-ordered-f{force}')
    perturbedConfig = configuration(f'eq{tag}-perturbed-f{force}')
    assert orderedConfig.equilibriumBeta == beta and orderedConfig.imagforce == force
    assert replace(perturbedConfig, perturbed=False) == orderedConfig
    ordered = _samplePeriodic(orderedConfig, 'cpu')
    perturbed = _samplePeriodic(perturbedConfig, 'cpu')

    assert torch.equal(ordered.positions, wave.positions)
    assert torch.equal(ordered.positions[:, 1], perturbed.positions[:, 1])
    columns = torch.arange(32).repeat(64)
    shift = ordered.positions.new_tensor(.01 * config.psep) * (1 - 2 * (columns % 2))
    _assert(perturbed.positions[:, 0], ordered.positions[:, 0] + shift)
    assert torch.all(perturbed.positions > ordered.positions.new_tensor(config.xmin))
    assert torch.all(perturbed.positions < ordered.positions.new_tensor(config.xmax))
    x = perturbed.positions[:, 0].reshape(64, 32)
    lx = config.xmax[0] - config.xmin[0]
    _assert(lx + x[:, 0] - x[:, -1], torch.full_like(x[:, 0], lx/32 + .02*config.psep))
    for state in (ordered, perturbed):
        assert torch.equal(state.masses, wave.masses)
        assert torch.equal(state.smoothingLengths, wave.smoothingLengths)
        assert torch.equal(state.densities, torch.ones_like(wave.densities))
        assert torch.count_nonzero(state.velocities) == 0
        assert torch.equal(state.field, state.field.new_tensor([1., 0., 0.]).expand_as(state.field))
        _assert((config.gamma-1.) * state.densities * state.internalEnergies,
                torch.full_like(state.densities, .5 * beta))
