"""Check the archived layer layout, numerical controls, and pressure startup."""

from dataclasses import replace

import numpy as np
import pytest
import torch
import warp as wp

from decks import configuration, settings
from warpSPH.initializers.spmhd import buildSPMHD as build
from warpSPH.modules.eos.idealGas import idealGasPressure
from warpSPH.sample.spmhd_layer import sampleLayer


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


def test_layer_decks_preserve_release_controls():
    nominal = configuration('kh64')
    assert nominal.case == 'kh'
    assert nominal.periodic == (True, True)
    assert nominal.psep == 1./64
    assert nominal.gamma == 1.66666667
    assert nominal.endTime == pytest.approx(.21)
    assert nominal.outputInterval == .035
    assert (nominal.ikernel, nominal.ihvar, nominal.imhd, nominal.imagforce, nominal.idivbzero) == (0, 3, 1, 2, 0)
    assert (nominal.courantFactor, nominal.forceFactor, nominal.hfact, nominal.tolh) == (.4, .25, 1.2, .001)
    assert (nominal.iav, nominal.iavlim, nominal.iavlimu, nominal.iavlimB) == (2, 1, 0, 0)
    assert (nominal.alphaMin, nominal.alphaUMin, nominal.alphaBMin, nominal.beta, nominal.avdecayconst) == (
        0., 1., 0., 2., .1)
    assert nominal.layerBx == .5
    assert nominal.backgroundBx == 0.
    assert configuration('kh64-weak') == replace(nominal, layerBx=.05)
    assert configuration('kh64-strong') == replace(nominal, layerBx=1.)
    assert configuration('kh64-half') == replace(nominal, courantFactor=.2)
    assert configuration('kh64-av2') == replace(nominal, iavlim=2)
    assert configuration('contact64') == replace(nominal, contact=True)
    assert configuration('contact64-nocond') == replace(nominal, contact=True, alphaUMin=0.)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=CUDA)])
@pytest.mark.parametrize(('nx', 'ny', 'nxMid', 'nyMid'), [(32, 10, 46, 27), (64, 19, 91, 53), (96, 28, 136, 79)])
@pytest.mark.parametrize('contact', [False, True])
def test_release_layer_primitives(device, nx, ny, nxMid, nyMid, contact):
    wp.init()
    config = configuration(f'{"contact" if contact else "kh"}{nx}')
    state = sampleLayer(config, device)
    xy = state.positions.cpu().numpy()
    vx, vy, vz = state.velocities.cpu().numpy().T
    bx = state.field[:, 0].cpu().numpy()
    nOuter = nx*ny
    n = 2*nOuter+nxMid*nyMid
    assert xy.shape == (n, 2)
    np.testing.assert_array_equal(state.UIDs.cpu().numpy(), np.arange(n))
    np.testing.assert_array_equal(state.kinds.cpu().numpy(), 0)
    tolerance = 5.e-14 if xy.dtype == np.float64 else 2.e-6
    for i, columns, rows, lo, height in [(0, nx, ny, -.5, .25), (nOuter, nx, ny, .25, .25),
                                         (2*nOuter, nxMid, nyMid, -.25, .5)]:
        j, k = np.indices((rows, columns))
        x = -.5 + (k + .25 + .5*(j % 2))/columns
        y = lo + (j + 1./6)*height/rows
        np.testing.assert_allclose(xy[i:i+rows*columns], np.column_stack((x.ravel(), y.ravel())),
                                   rtol=0., atol=tolerance)
    x, y = xy.T
    mid = np.abs(y) < .25
    rho = np.where(mid, 2., 1.)
    np.testing.assert_array_equal(state.densities.cpu().numpy(), rho)
    np.testing.assert_allclose(state.masses.cpu().numpy(), .25/nOuter, rtol=tolerance, atol=0.)
    np.testing.assert_allclose(state.smoothingLengths.cpu().numpy(), config.hfact*np.sqrt(.25/(rho*nOuter)),
                               rtol=tolerance, atol=0.)
    np.testing.assert_array_equal(vz, 0.)
    np.testing.assert_array_equal(state.field[:, 1:].cpu().numpy(), 0.)
    pressure = idealGasPressure(state.densities, state.internalEnergies, config.gamma).cpu().numpy()
    if contact:
        np.testing.assert_array_equal(vx, 0.)
        np.testing.assert_array_equal(vy, 0.)
        np.testing.assert_array_equal(bx, np.where(mid, 1.5, .5))
        np.testing.assert_allclose(pressure+.5*bx**2, 2.625, rtol=tolerance, atol=0.)
    else:
        np.testing.assert_array_equal(vx, np.where(mid, -.5, .5))
        phase = 2.*3.1415926536*(x+.5)*6.
        vertical = .025*np.sin(phase)*(1.*(np.abs(y+.25) < .025) - 1.*(np.abs(y-.25) < .025))
        np.testing.assert_allclose(vy, vertical, rtol=0., atol=tolerance)
        np.testing.assert_array_equal(bx, .5)
        np.testing.assert_allclose(pressure, 2.5, rtol=tolerance, atol=0.)


@pytest.mark.parametrize('case', ['kh96', 'kh96-weak', 'kh96-strong'])
def test_unseeded_shear_removes_only_transverse_perturbation(case):
    wp.init()
    nominal = configuration(case)
    name = case+'-unseeded'
    config = configuration(name)
    assert config == replace(nominal, unseeded=True)
    assert 'unseeded' not in settings(case, nominal)['config']
    assert settings(name, config)['config']['unseeded']
    before = sampleLayer(nominal, 'cpu')
    after = sampleLayer(config, 'cpu')
    assert torch.count_nonzero(before.velocities[:, 1]) > 0
    assert torch.count_nonzero(after.velocities[:, 1]) == 0
    torch.testing.assert_close(after.velocities[:, ::2], before.velocities[:, ::2], rtol=0., atol=0.)
    for field in ('positions', 'densities', 'masses', 'field', 'internalEnergies', 'smoothingLengths', 'supports'):
        torch.testing.assert_close(getattr(after, field), getattr(before, field), rtol=0., atol=0.)


def test_release_resolution_preserves_raw_row_counts():
    wp.init()
    config = configuration('kh256')
    assert config == replace(configuration('kh96'), psep=1./256.)
    state = sampleLayer(config, 'cpu')
    assert state.positions.shape == (113546, 2)
    assert torch.count_nonzero(state.densities == 1.) == 2*256*74
    assert torch.count_nonzero(state.densities == 2.) == 362*209
    torch.testing.assert_close(state.masses, torch.full_like(state.masses, .25/(256*74)))


@CUDA
@pytest.mark.parametrize('case', ['kh32', 'contact32'])
def test_startup_reimposes_layer_pressure_after_summing_density(case):
    config = configuration(case)
    system = build(config)
    state = system.state
    mid = state.positions[:, 1].abs() < .25
    assert (state.densities - torch.where(mid, 2., 1.)).abs().max() > .1
    field = state.field[:, 0] * state.densities
    pressure = idealGasPressure(state.densities, state.internalEnergies, config.gamma)
    tol = 6.*torch.finfo(field.dtype).eps
    # Second conversion redeposits the native B/rho variable using its own sum.
    expected = torch.full_like(pressure, 2.5)
    bx = torch.full_like(field, config.layerBx)
    if config.contact:
        expected[mid] = 1.5
        bx[mid] = 1.5
    torch.testing.assert_close(field, bx, rtol=tol, atol=0.)
    # The second density iteration is seeded by converged h from the first.
    torch.testing.assert_close(pressure, expected, rtol=config.tolh, atol=0.)
