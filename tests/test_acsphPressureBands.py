"""Saved-state measurements must distinguish a row artifact from hydrostatics."""
import numpy as np
import pytest
from scripts.acsph_reference.pressure_bands import pressure_bands


def tank():
    x, y = np.meshgrid(np.arange(12)+.25, np.arange(8)+.5)
    positions = np.column_stack((x.ravel(), y.ravel()))
    return positions, np.ones(len(positions), dtype=bool)


def test_linear_hydrostatic_profile_has_no_bottom_row_curvature():
    x, f = tank()
    result = pressure_bands(x, 20-2*x[:, 1], f, 1., floor=0.)
    assert result['bottom']['rowSecondDifference']['count'] == 6
    assert result['bottom']['rowSecondDifference']['rms'] == 0
    assert result['upperSurface']['count'] == 12
    assert result['upperSurface']['mean'] == 5


def test_single_row_pressure_stripe_is_detected():
    x, f = tank()
    p = 20-2*x[:, 1]
    p[x[:, 1] < 1] += 7
    result = pressure_bands(x, p, f, 1., floor=0.)
    assert result['bottom']['rowSecondDifference']['rms'] == 7
    # A bottom stripe cannot contaminate this independent surface selection.
    assert result['upperSurface']['mean'] == 5


def test_wall_adjacent_top_samples_are_excluded():
    x, f = tank()
    walls = np.array([[a, 8.] for a in x[x[:, 1] == 7.5, 0]])
    x = np.vstack((x, walls))
    f = np.r_[f, np.zeros(len(walls), dtype=bool)]
    result = pressure_bands(x, np.ones(len(x)), f, 1.)
    assert result['upperSurface']['count'] == 0


def test_empty_or_nonfinite_input_is_rejected():
    x, f = tank()
    with pytest.raises(ValueError):
        pressure_bands(x, np.full(len(x), np.nan), f, 1.)
    with pytest.raises(ValueError):
        pressure_bands(x, np.zeros(len(x)), ~f, 1.)
