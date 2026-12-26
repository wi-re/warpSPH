"""Tests for the pinned Phantom wave fixtures, with no solver integration."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from warpSPHCore import get_torch_precision

from phantom_reference import comparePhantomWave, readPhantomDump, scorePhantomWave
from warpSPH.sample.spmhd_phantom import (
    XMAX, XMIN, phantomWaveGeometry, phantomWaveResolution, samplePhantomWave,
)

_REPORTS = Path(__file__).resolve().parents[2]/'reports/spmhd'
_STOCK = _REPORTS/'matched26/phantom'
_REFINEMENT = _REPORTS/'waves3d/refinement'


def _fixture(case, name):
    path = _STOCK/case/name if phantomWaveResolution(case) == 16 else _REFINEMENT/case/'setup'/name
    if not path.is_file():
        pytest.skip(f'Phantom v1.0 reference evidence unavailable at {path}')
    return readPhantomDump(path)


@pytest.mark.parametrize('case', ['fast16', 'slow16', 'fast22', 'slow22', 'fast32', 'slow32'])
def test_native_wave_setup_matches_release(case):
    if get_torch_precision() != torch.float64:
        pytest.skip('The Phantom setup comparison requires warpSPHCore_PRECISION=float64')
    nx = phantomWaveResolution(case)
    reference = _fixture(case, f'wave{nx}_00000.tmp')
    wp.init()
    config = SimpleNamespace(case=case, xmin=XMIN, xmax=XMAX, dim=3, psep=3./nx,
                             gamma=5./3., hfact=1., radius=3., alphaMin=0., alphaBMin=1.)
    # Isolated setup kernel only. The SPMHD solver is CUDA-only.
    state = samplePhantomWave(config, 'cpu')
    candidate = dict(x=state.positions.numpy(), v=state.velocities.numpy(), B=state.field.numpy(),
                     u=state.internalEnergies.numpy(), h=state.smoothingLengths.numpy(),
                     rho=state.densities.numpy())
    for key, field in candidate.items():
        np.testing.assert_allclose(field, reference[key], atol=4.e-16, rtol=0.)
    np.testing.assert_array_equal(state.masses.numpy(), reference['mass'])
    np.testing.assert_array_equal(state.supports.numpy(), config.radius*reference['h'])


@pytest.mark.parametrize('case, shape', [
    ('fast16', (16, 10, 9)), ('slow22', (22, 12, 12)), ('fast32', (32, 18, 18)),
])
def test_closepacked_wave_resolution(case, shape):
    assert phantomWaveGeometry(phantomWaveResolution(case)) == shape


@pytest.mark.parametrize('case, time, rhoL1, byL1, bySPLASH', [
    ('fast16', .5, 1.025545017404976e-4, 4.02676089519398e-5, 4.026346101212873e-5),
    ('slow16', 2., 1.025537664679187e-4, 4.539947494409298e-5, 4.539995911764146e-5),
])
def test_phantom_dump_score_matches_recorded_norms(case, time, rhoL1, byL1, bySPLASH):
    small = _fixture(case, 'evolution/wave16_00001')
    assert small['small'] and 'B' not in small
    assert small['x'].dtype == np.float32
    assert small['mass'] == .0046875
    np.testing.assert_allclose(small['time'], time/10., atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(small['rho'], small['mass']/small['h']**3, atol=5.e-16, rtol=0.)
    assert set(scorePhantomWave(small, case)['analytic']) == {'rho'}

    end = _fixture(case, 'evolution/wave16_00010')
    assert not end['small'] and end['x'].dtype == np.float64
    np.testing.assert_allclose(end['time'], time, atol=2.e-15, rtol=0.)
    score = scorePhantomWave(end, case)
    assert score['analytic']['rho']['L1'] == pytest.approx(rhoL1, abs=1.e-15)
    assert score['analytic']['By']['L1'] == pytest.approx(byL1, abs=1.e-15)
    assert score['historicalBy']['L1'] == pytest.approx(bySPLASH, abs=1.e-15)
    assert score['historicalBy']['particles'] == 1440


def test_raw_scores_match_labels_and_respect_periodic_wrap():
    reference = dict(x=np.array([[-1.49, -.1, -.7]]), rho=np.array([1.]),
                     box=np.array([XMIN, XMAX]), time=.5)
    candidate = dict(x=np.array([1.49]), y=np.array([-.1]), z=np.array([.7]),
                     rho=np.array([1.1]), time=.5)
    score = comparePhantomWave(candidate, reference)
    assert score['timeDifference'] == 0.
    assert score['fields']['x']['Linf'] == pytest.approx(.02)
    assert score['fields']['y']['Linf'] == 0.
    assert score['fields']['z']['Linf'] == pytest.approx(.1)
    assert score['fields']['rho']['Linf'] == pytest.approx(.1)
