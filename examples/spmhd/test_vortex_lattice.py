"""Check the frozen Nyquist stiffness signs and Core stage agreement on CPU."""
import pytest

from warpSPHCore import get_torch_precision
import torch

from vortex_lattice import measure


# Signs in Cartesian polarization order (displacement parallel, perpendicular
# to the magnetic field). Each tuple of pairs follows parallel k, perpendicular
# k and the checkerboard. A zero is a neutral mode at exact Nyquist.
CUBIC = {
    'unshifted': ((-1, -1), (-1, -1), (1, 1)),
    'gas': ((1, 0), (1, 0), (-1, 0)),
    'fixedVolumeFrozen': ((1, -1), (1, -1), (-1, 1)),
    'blendedVolumeFrozen': ((-1, -1), (-1, -1), (1, 1)),
}
WENDLAND = {
    'unshifted': ((1, 1), (1, 1), (1, 1)),
    'gas': ((-1, 0), (-1, 0), (-1, 0)),
    'fixedVolumeFrozen': ((-1, 1), (-1, 1), (-1, 1)),
    'blendedVolumeFrozen': ((1, 1), (1, 1), (1, 1)),
}


@pytest.mark.parametrize('kernel, signs', [('cubic', CUBIC), ('wendland2', WENDLAND)])
def test_frozen_lattice_response(kernel, signs):
    if get_torch_precision() != torch.float64:
        pytest.skip('frozen stiffness finite differences require FP64')
    row = measure(16, kernel)
    assert row['maxIdentityResidual'] < 1e-10
    assert 0.996 < row['offsets']['fixedVolumeFrozen'] < 0.998
    assert row['chi'] == pytest.approx(0.96)
    assert row['offsets']['blendedVolumeFrozen'] == pytest.approx(0.96 * row['offsets']['fixedVolumeFrozen'])
    for modeIndex, mode in enumerate(row['modes'].values()):
        assert max(mode['parityRates'].values()) < 1e-10
        for name, values in mode['cases'].items():
            assert values['errorDx2Max'] < 2e-8
            assert max(abs(value) for value in values['stiffnessDx2'][2]) < 1e-12
            for axis, sign in enumerate(signs[name][modeIndex]):
                value = values['stiffnessDx2'][axis][axis]
                observed = 0 if abs(value) < 1e-9 else (1 if value > 0 else -1)
                assert observed == sign
