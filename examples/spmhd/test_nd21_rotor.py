"""Regression checks for the released rotor geometry and motion diagnostics."""
import numpy as np
import pytest

from nd21_rotor_metrics import compare


def test_rotor_initial_hexagonal_lattices():
    import warp as wp
    from decks import configuration
    from warpSPH.sample.spmhd_rotor import sampleRotor

    wp.init()
    state = sampleRotor(configuration('mrotor'), 'cpu')
    xy = state.positions.numpy()
    v = state.velocities.numpy()
    nAmbient, nDisk = 44553, 14563
    assert xy.shape == (nAmbient+nDisk, 2)
    np.testing.assert_allclose(xy[:2], [[-.49875, -.5+1./1380], [-.49375, -.5+1./1380]])
    np.testing.assert_allclose(xy[200], [-.49625, -.5+7./1380])
    radii = np.linalg.norm(xy, axis=1)
    assert np.all(radii[:nAmbient] >= .1)
    assert np.all(radii[nAmbient:] < .1)
    np.testing.assert_array_equal(state.densities.numpy()[:nAmbient], 1.)
    np.testing.assert_array_equal(state.densities.numpy()[nAmbient:], 10.)
    np.testing.assert_array_equal(v[:nAmbient], 0.)
    np.testing.assert_allclose(v[nAmbient:, :2], 20.*xy[nAmbient:, ::-1]*[-1., 1.], rtol=2.e-7)
    np.testing.assert_allclose(state.masses.numpy(), 2.1698750572163203e-5)
    np.testing.assert_allclose(state.field[:, 0].numpy(), 1.4104739588671018)


def test_rotor_diagnostics_follow_initial_disk_membership():
    shape = (2, 3)
    zeros = np.zeros(shape)
    reference = dict(
        time=np.array([0., .1]), m=np.ones(shape),
        x=np.array([[-.05, .05, .2], [-.15, .15, .01]]),
        y=np.array([[-.02, .02, 0.], [-.03, .03, 0.]]),
        vx=zeros, vy=np.array([[-1., 1., 0.], [-.2, .2, 1.]]), vz=zeros,
        Bx=2.*np.ones(shape), By=zeros, Bz=zeros,
        rho=np.ones(shape), p=np.ones(shape))
    warp = dict(reference, p=reference['p']+.25)
    result = compare(reference, warp)
    motion = result['motion']['ndspmhd']
    assert motion['diskParticles'] == 2
    assert motion['diskLz'] == pytest.approx([.1, .06])
    assert motion['ambientLz'] == pytest.approx([0., .01])
    assert motion['diskRmsX'] == pytest.approx([.05, .15])
    assert motion['diskRmsY'] == pytest.approx([.02, .03])
    assert motion['diskWidthRatio'] == pytest.approx([2.5, 5.])
    assert result['fields']['pressure']['rms'] == pytest.approx([.25, .25])
    assert result['fields']['magneticPressure']['peakRelease'] == pytest.approx([2., 2.])
