"""Check the magnetized blast controls and the Warp primitive sampler."""
from dataclasses import replace

import numpy as np
import pytest
import torch
import warp as wp

from decks import configuration
from warpSPH.modules.eos.idealGas import idealGasPressure
from warpSPH.sample.spmhd_blast import sampleBlast


def test_blast_decks_preserve_matched_controls():
    rotor = configuration('mrotor')
    for nx in (32, 64, 128):
        config = configuration(f'blast{nx}')
        assert config == replace(
            rotor, case='mblast', psep=1./nx, gamma=1.4, endTime=.02, outputInterval=.002)
        assert config.periodic == (True, True)
    nominal = configuration('blast64')
    assert configuration('blast64-half') == replace(nominal, courantFactor=nominal.courantFactor/2.)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA sampler'))])
@pytest.mark.parametrize(('nx', 'ny'), [(32, 36), (64, 74), (128, 148)])
def test_blast_periodic_hexagonal_primitives(nx, ny, device):
    wp.init()
    config = configuration(f'blast{nx}')
    state = sampleBlast(config, device)
    xy = state.positions.cpu().numpy()
    assert xy.shape == (nx*ny, 2)
    np.testing.assert_allclose(xy[:2], [[-.5+.25/nx, -.5+1./(6*ny)], [-.5+1.25/nx, -.5+1./(6*ny)]])
    np.testing.assert_allclose(xy[nx], [-.5+.75/nx, -.5+7./(6*ny)])
    np.testing.assert_allclose(xy[-1], [.5-.25/nx, .5-5./(6*ny)])
    np.testing.assert_array_equal(state.UIDs.cpu().numpy(), np.arange(nx*ny))
    np.testing.assert_array_equal(state.kinds.cpu().numpy(), 0)
    np.testing.assert_array_equal(state.velocities.cpu().numpy(), 0.)
    np.testing.assert_array_equal(state.field[:, 0].cpu().numpy(), 10.)
    np.testing.assert_array_equal(state.field[:, 1:].cpu().numpy(), 0.)
    np.testing.assert_array_equal(state.densities.cpu().numpy(), 1.)
    np.testing.assert_allclose(state.masses.cpu().numpy(), 1./(nx*ny))
    np.testing.assert_allclose(state.smoothingLengths.cpu().numpy(), config.hfact/np.sqrt(nx*ny))
    pressure = idealGasPressure(state.densities, state.internalEnergies, config.gamma)
    heated = np.square(xy).sum(axis=1) < .125**2
    assert np.any(heated) and np.any(~heated)
    np.testing.assert_allclose(pressure.cpu().numpy(), np.where(heated, 100., 1.))
