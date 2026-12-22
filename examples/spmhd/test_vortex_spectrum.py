"""Verify label ordering, spectral normalization and vortex error sampling."""
import math

import pytest
import torch

from vortex import vortexMetrics
from vortex_spectrum import LabelVelocitySpectrum
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.sample.spmhdVortex import vortexSPMHD


@pytest.mark.parametrize('nx', (64, 128, 256))
def test_label_spectrum_resolves_radial_shell_and_exact_nyquist_bins(nx):
    uid = torch.arange(nx * nx, dtype=torch.int32)
    x, y = uid % nx, uid // nx
    error = torch.zeros((nx * nx, 3), dtype=torch.float64)
    lowFrequency = 2 * math.pi * (nx // 16) / nx
    # Both components are below nx/4 individually. Their radial frequency
    # exceeds nx/4 and must be counted in the high-frequency shell.
    diagonalFrequency = 2 * math.pi * (3 * nx // 16) / nx
    parityX, parityY = (1 - 2 * x.remainder(2)).double(), (1 - 2 * y.remainder(2)).double()
    error[:, 0] = (0.3 * (lowFrequency * x.double()).cos()
                   + 0.2 * (diagonalFrequency * (x + y).double()).cos()
                   + 0.1 * parityX + 0.15 * parityY + 0.4 * parityX * parityY)
    error[:, 1] = 0.06
    # Reordering the particle arrays must not change a label-space spectrum.
    shuffled = torch.randperm(uid.numel(), generator=torch.Generator().manual_seed(17))
    result = LabelVelocitySpectrum(nx, 'cpu').metrics(error[shuffled], uid[shuffled])
    smooth = 0.3**2 / 2 + 0.06**2
    high = 0.2**2 / 2 + 0.1**2 + 0.15**2 + 0.4**2
    expected = dict(labelVelocityErrorRMS=math.sqrt(smooth + high),
                    labelSmoothErrorRMS=math.sqrt(smooth), labelHighErrorRMS=math.sqrt(high),
                    labelHighErrorFraction=high / (smooth + high),
                    labelNyquistXErrorRMS=0.1, labelNyquistYErrorRMS=0.15,
                    labelCheckerboardErrorRMS=0.4, labelParsevalResidual=0.)
    assert {name: float(value) for name, value in result.items()} == pytest.approx(expected, rel=1e-12, abs=2e-14)


def test_odd_lattice_has_no_exact_nyquist_and_zero_error_has_zero_fraction():
    nx = 17
    uid = torch.arange(nx * nx, dtype=torch.int32)
    x = (uid % nx).double()
    error = torch.zeros((nx * nx, 3), dtype=torch.float64)
    diagnostic = LabelVelocitySpectrum(nx, 'cpu')
    assert all(float(value) == 0. for value in diagnostic.metrics(error, uid).values())
    error[:, 2] = (2 * math.pi * (nx // 2) * x / nx).cos()
    result = diagnostic.metrics(error, uid)
    for key in ('labelCheckerboardErrorRMS', 'labelNyquistXErrorRMS', 'labelNyquistYErrorRMS'):
        assert result[key] == 0.
    assert float(result['labelHighErrorFraction']) == pytest.approx(1.)
    assert float(result['labelHighErrorRMS']) == pytest.approx(math.sqrt(0.5))


def test_vortex_spectrum_compares_deformed_particles_to_current_analytic_state():
    nx = 16
    model = SPMHDConfig()
    system, config, _, vortex = vortexSPMHD(nx, model=model, boost=1.)
    state = system.state
    currentTime = 0.37
    x = state.positions.clone()
    field = x.new_tensor([currentTime, 0.])
    state.positions = x + field + 0.02 * (2 * math.pi * x).sin()
    reference = vortex.reference(state.positions, currentTime)
    state.velocities = reference['velocity'].clone()
    assert float(vortexMetrics(system, currentTime, config, model, vortex)['labelVelocityErrorRMS']) == 0.

    # Derive x parity from the original positions, independently of the UID scatter.
    ix = ((x[:, 0] + 0.5) * nx - 0.5).round().to(torch.int64)
    state.velocities[:, 1] += 0.01 * (1 - 2 * ix.remainder(2))
    metrics = vortexMetrics(system, currentTime, config, model, vortex)
    assert metrics['labelVelocityErrorRMS'] == pytest.approx(0.01)
    assert metrics['labelNyquistXErrorRMS'] == pytest.approx(0.01)
    assert metrics['labelNyquistYErrorRMS'] < 1e-7
    assert metrics['labelCheckerboardErrorRMS'] < 1e-7
    assert metrics['labelHighErrorFraction'] == pytest.approx(1.)
    assert metrics['labelParsevalResidual'] < 1e-9


def test_saved_spectrum_checks_partition_and_zero_error():
    from validate_vortex import validSpectrum

    exact = dict(labelVelocityErrorRMS=0., labelSmoothErrorRMS=0., labelHighErrorRMS=0.,
                 labelHighErrorFraction=0., labelParsevalResidual=0.)
    assert validSpectrum(exact)
    sample = exact | dict(labelVelocityErrorRMS=5., labelSmoothErrorRMS=3.,
                          labelHighErrorRMS=4., labelHighErrorFraction=0.64)
    assert validSpectrum(sample)
    for key, value in [('labelHighErrorFraction', 0.8), ('labelHighErrorRMS', 2.),
                       ('labelParsevalResidual', 1e-4), ('labelVelocityErrorRMS', float('nan'))]:
        assert not validSpectrum(sample | {key: value})
