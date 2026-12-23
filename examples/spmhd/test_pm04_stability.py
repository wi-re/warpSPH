"""Checks of the static Paper I alternating-mode diagnostic."""
import pytest
import torch
from warpSPHCore import get_torch_precision

from warpSPH.modules.timestep.pm04 import COURANT

from pm04_stability import (MIXED_VELOCITY, PLATEAUS, analyticMode, historyAmplification, measureMode,
                            transverseVelocityAmplification)


@pytest.mark.skipif(get_torch_precision() != torch.float64, reason='finite-difference probe requires FP64')
@pytest.mark.parametrize('side', ['left', 'right'])
def test_alternating_mode_on_uniform_plateau(side):
    plateau = PLATEAUS[side]
    fast, stiffness, damping = analyticMode(plateau)
    measured = measureMode(plateau)
    assert measured['stiffnessDx2'] == pytest.approx([stiffness, 0., 0.], rel=5e-8, abs=1e-8)
    assert measured['mixedDampingDx'] == pytest.approx(
        [damping * component for component in MIXED_VELOCITY], rel=1e-8, abs=1e-10)
    assert measured['transverseDampingDx'] == pytest.approx([0., 0., 0.], abs=1e-8)
    assert measured['densityRateDxOverPerturbation'] < 1e-8
    assert measured['fieldRateDxOverPerturbation'] < 1e-8
    assert measured['switchRateDxOverPerturbation'] < 1e-8
    assert measured['courantRateDx'] == pytest.approx(2 * fast / 1.5, rel=1e-12)
    full = measured['fullEpsilonSlopes']
    half = measured['halfEpsilonSlopes']
    # Compact-cutoff contributions and the approach correction are both
    # first order in epsilon in the raw estimates.
    assert half['stiffnessDx2'][1] == pytest.approx(full['stiffnessDx2'][1] / 2, rel=1e-4)
    assert half['mixedDampingDx'][0] - damping == pytest.approx(
        (full['mixedDampingDx'][0] - damping) / 2, rel=1e-4, abs=1e-10)


def test_history_predictor_resolves_timestep_effect():
    left, right = PLATEAUS['left'], PLATEAUS['right']
    fast, stiffness, damping = analyticMode(left)
    dt = COURANT * 1.5 * left.spacing / (2 * fast)
    assert historyAmplification(stiffness, damping, 0.) == 1.
    assert historyAmplification(stiffness, damping, dt / left.spacing) == pytest.approx(1.040768516)
    assert historyAmplification(stiffness, damping, dt / (2 * left.spacing)) == pytest.approx(0.992454175)
    assert 0.96 < transverseVelocityAmplification(damping, dt / left.spacing) < 0.97
    assert transverseVelocityAmplification(0., dt / left.spacing) == 1.
    _, stiffness, damping = analyticMode(right)
    assert historyAmplification(stiffness, damping, dt / right.spacing) < 1.
