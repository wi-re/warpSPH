"""Check current-sheet controls, lattice, and startup pressure conversion."""

from dataclasses import replace

import numpy as np
import pytest
import torch
import warp as wp

from decks import configuration, settings
from nd21_2d_reference import CASES, SHEET_STRESS_CASES
from warpSPH.initializers.spmhd import buildSPMHD as build
from warpSPH.modules.eos.idealGas import idealGasPressure
from warpSPH.sample.spmhd_sheet import sampleSheet


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@pytest.mark.parametrize('changes', [dict(xmin=(-.5, -.5)), dict(xmax=(1., 1.)), dict(fixedX=True)])
def test_current_sheet_requires_published_geometry(changes):
    with pytest.raises(ValueError, match='periodic square'):
        replace(configuration('sheet64'), **changes)


def test_current_sheet_decks_use_rotor_controls():
    rotor = configuration('mrotor')
    for nx in (32, 64, 128, 256):
        config = configuration(f'sheet{nx}')
        assert config == replace(rotor, case='msheet', psep=2./nx, xmin=(0., 0.), xmax=(2., 2.),
                                 endTime=.5, outputInterval=.1)
        assert config.periodic == (True, True)
    nominal = configuration('sheet64')
    assert configuration('sheet64-half') == replace(nominal, courantFactor=.15)
    assert configuration('sheet64-noar') == replace(nominal, alphaBMin=0.)
    for nx in (32, 64, 128):
        assert configuration(f'sheet{nx}-long-noar') == replace(configuration(f'sheet{nx}-long'), alphaBMin=0.)
    assert configuration('sheet64-long-noar-half') == replace(configuration('sheet64-long-noar'), courantFactor=.15)
    for nx in (32, 64, 128):
        assert configuration(f'sheet{nx}-long') == replace(
            configuration(f'sheet{nx}'), endTime=4., outputInterval=.5)


@pytest.mark.parametrize('case', SHEET_STRESS_CASES[1:])
def test_conservative_sheet_configuration_matches_reference_force(case):
    baseline = configuration(case.removesuffix('-f2'))
    config = configuration(case)
    assert config == replace(baseline, imagforce=2)
    recorded = settings(case, config)
    assert recorded['deck']['imagforce'] == recorded['config']['imagforce'] == CASES[case].imagforce


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=CUDA)])
@pytest.mark.parametrize(('nx', 'ny'), [(32, 36), (64, 74), (128, 148), (256, 296)])
def test_current_sheet_lattice_and_primitives(device, nx, ny):
    wp.init()
    config = configuration(f'sheet{nx}')
    state = sampleSheet(config, device)
    xy = state.positions.cpu().numpy()
    assert xy.shape == (nx*ny, 2)
    j, i = np.indices((ny, nx))
    x = (i+.25+.5*(j % 2))*2./nx
    y = (j+1./6)*2./ny
    tol = 5.e-14 if xy.dtype == np.float64 else 2.e-6
    np.testing.assert_allclose(xy, np.column_stack((x.ravel(), y.ravel())), rtol=0., atol=tol)
    np.testing.assert_array_equal(state.UIDs.cpu().numpy(), np.arange(nx*ny))
    np.testing.assert_array_equal(state.kinds.cpu().numpy(), 0.)
    np.testing.assert_array_equal(state.densities.cpu().numpy(), 1.)
    np.testing.assert_allclose(state.masses.cpu().numpy(), 4./(nx*ny), rtol=tol, atol=0.)
    np.testing.assert_allclose(state.velocities[:, 0].cpu().numpy(), .1*np.sin(3.1415926536*y.ravel()),
                               rtol=0., atol=tol)
    np.testing.assert_array_equal(state.velocities[:, 1:].cpu().numpy(), 0.)
    by = state.field[:, 1].cpu().numpy()
    np.testing.assert_array_equal(by, np.where((x.ravel() >= .5) & (x.ravel() <= 1.5), -1., 1.))
    np.testing.assert_array_equal(state.field[:, ::2].cpu().numpy(), 0.)
    assert by.sum() == 0.
    pressure = idealGasPressure(state.densities, state.internalEnergies, config.gamma).cpu().numpy()
    np.testing.assert_allclose(pressure+.5*by**2, .6, rtol=tol, atol=0.)


@CUDA
def test_current_sheet_startup_reimposes_pressure_and_isolates_resistivity():
    nominal = configuration('sheet64')
    active = build(nominal)
    inactive = build(configuration('sheet64-noar'))
    state = active.state
    torch.testing.assert_close(state.positions, inactive.state.positions, rtol=0., atol=0.)
    torch.testing.assert_close(state.field, inactive.state.field, rtol=0., atol=0.)
    torch.testing.assert_close(state.internalEnergies, inactive.state.internalEnergies, rtol=0., atol=0.)
    pressure = idealGasPressure(state.densities, state.internalEnergies, nominal.gamma)
    torch.testing.assert_close(pressure, torch.full_like(pressure, .1), rtol=nominal.tolh, atol=0.)
    bx, by, bz = (state.densities[:, None]*state.field).T
    torch.testing.assert_close(by.abs(), torch.ones_like(by), rtol=4.*torch.finfo(by.dtype).eps, atol=0.)
    assert torch.count_nonzero(bx) == torch.count_nonzero(bz) == 0
    heat = active.rates.dudt-inactive.rates.dudt
    assert heat.min() >= 0. and heat.max() > 0.
    assert torch.count_nonzero(active.rates.dbdt[:, 1]-inactive.rates.dbdt[:, 1]) > 0
