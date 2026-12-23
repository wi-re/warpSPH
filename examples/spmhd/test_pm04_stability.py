"""Checks of the static Paper I lattice diagnostics."""
import math

import numpy as np
import pytest
import torch
from warpSPHCore import get_torch_precision

from warpSPH.modules.timestep.pm04 import COURANT

from pm04_stability import (MIXED_VELOCITY, PLATEAUS, analyticMode, bandSummary, fourierSymbol,
                            historyAmplification, measureFourierDirection, measureMode, sampleRightParity,
                            transverseVelocityAmplification)


requiresFP64 = pytest.mark.skipif(get_torch_precision() != torch.float64, reason='finite-difference probe requires FP64')


@requiresFP64
@pytest.mark.parametrize('figure', [2, 3])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_alternating_mode_on_uniform_plateau(figure, side):
    plateau = PLATEAUS[figure][side]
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
    # Both the compact cutoff and the approach correction leave O(epsilon)
    # contributions in the raw estimates.
    if plateau.fieldY:
        assert half['stiffnessDx2'][1] == pytest.approx(full['stiffnessDx2'][1] / 2, rel=1e-4)
    assert half['mixedDampingDx'][0] - damping == pytest.approx(
        (full['mixedDampingDx'][0] - damping) / 2, rel=1e-4, abs=1e-10)


@pytest.mark.parametrize('figure,side,expected', [
    (2, 'left', (1.040768516, 0.992454175)),
    (2, 'right', (0.995722363, 0.997718594)),
    (3, 'left', (1.243707410, 0.998398670)),
    (3, 'right', (1.000285898, 0.997946812)),
])
def test_history_predictor_resolves_timestep_effect(figure, side, expected):
    left = PLATEAUS[figure]['left']
    plateau = PLATEAUS[figure][side]
    fast, _, _ = analyticMode(left)
    _, stiffness, damping = analyticMode(plateau)
    dtOverDx = COURANT * 1.5 * left.spacing / (2 * fast * plateau.spacing)
    assert historyAmplification(stiffness, damping, 0.) == 1.
    assert historyAmplification(stiffness, damping, dtOverDx) == pytest.approx(expected[0])
    assert historyAmplification(stiffness, damping, dtOverDx / 2) == pytest.approx(expected[1])
    assert transverseVelocityAmplification(damping, dtOverDx) < 1.
    assert transverseVelocityAmplification(0., dtOverDx) == 1.


@requiresFP64
@pytest.mark.parametrize('figure,side,mode', [(2, 'left', 11), (2, 'right', 7),
                                             (3, 'left', 18), (3, 'right', 10)])
def test_fourier_symbol_against_signed_pair_derivative(figure, side, mode):
    plateau = PLATEAUS[figure][side]
    direction = np.array([0.7, 1., -0.4, 0.2, -0.13, 0.22, -0.17, 0.28])
    symbol = fourierSymbol(plateau, 2 * math.pi * mode / 40)
    measured = measureFourierDirection(plateau, mode, direction)
    np.testing.assert_allclose(measured, symbol @ direction, rtol=3e-7, atol=2e-8)


@requiresFP64
@pytest.mark.parametrize('side,pair', [('left', (3, 7)), ('right', (2, 6))])
def test_ungated_alfven_pair_derivative(side, pair):
    plateau = PLATEAUS[3][side]
    direction = np.zeros(8)
    direction[list(pair)] = (0.4, -0.6)
    mode = 7
    conservative = fourierSymbol(plateau, 2 * math.pi * mode / 40, projectedDamping=False)
    measured = measureFourierDirection(plateau, mode, direction)
    np.testing.assert_allclose(measured, conservative @ direction, rtol=1e-8, atol=1e-9)
    assert np.max(np.abs(np.delete(measured, pair))) < 1e-8


def test_tensile_plateau_spatial_response_and_projected_onset():
    left, right = PLATEAUS[3]['left'], PLATEAUS[3]['right']
    assert right.compressionStress == pytest.approx(-0.4)
    conservative = fourierSymbol(right, math.pi / 2, projectedDamping=False)
    # Eliminate the first-order density/energy variables on the axial wave.
    stiffness = -(conservative[1, 0] + conservative[1, 4] * conservative[4, 1]
                  + conservative[1, 5] * conservative[5, 1])
    assert stiffness == pytest.approx(7.1415069979)
    fast, _, _ = analyticMode(left)
    for plateau, threshold in ((left, 0.41937), (right, 0.78710)):
        scan = bandSummary(plateau, 1.5 * left.spacing / (2 * fast * plateau.spacing), points=512)
        assert scan['maxConservativeSpatialGrowthTimesDx'] < 1e-10
        assert scan['maxProjectedSpatialGrowthTimesDx'] < 1e-10
        assert scan['projectedCourantOnset'] == pytest.approx(threshold, abs=5e-5)
        assert scan['fullPeakGainAndThetaOverPi'][0] > 1.
        assert scan['halfPeakGainAndThetaOverPi'][0] <= 1 + 1e-11
        assert scan['halfUngatedAlfvenPeakGainAndThetaOverPi'][0] > 1.


@requiresFP64
def test_switch_on_right_spacing_seeds_axial_nyquist_force():
    measured = sampleRightParity(3)
    assert measured['initialDtFromSample'] == pytest.approx(0.0002541504358896326, rel=1e-12)
    assert measured['signedFractionalGapAlternation'] == pytest.approx(0.02581401372)
    axial, vy, vz = measured['signedAccelerationAlternation']
    assert axial == pytest.approx(measured['axialAccelerationFromLinearSeed'], rel=4e-4)
    assert abs(vy) < 1e-12 and abs(vz) < 1e-12
