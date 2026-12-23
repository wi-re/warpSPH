"""Static checks for the vector data in the retained Paper I preprint."""
from pathlib import Path

import numpy as np
import pytest

from pm04_figure import FIELDS, PAPER, extract


_REPORT = Path(__file__).resolve().parents[2] / 'reports' / 'spmhd' / 'pm04'


@pytest.fixture
def paper():
    pdf = _REPORT / 'source' / 'paper.pdf'
    if not pdf.is_file():
        pytest.skip('The retained vector preprint is absent')
    pytest.importorskip('pypdf')
    return pdf


def test_figure_extractor_rejects_unsupported_figure_and_pdf(tmp_path):
    pdf = tmp_path / 'other.pdf'
    pdf.write_bytes(b'%PDF-1.4')
    with pytest.raises(ValueError, match='Figure 2 or 3'):
        extract(pdf, figure=4)
    with pytest.raises(ValueError, match='documented SHA-256'):
        extract(pdf, figure=3)


def test_figure2_keeps_archived_fields_and_default_interface(paper):
    archive = _REPORT / 'figure.npz'
    if not archive.is_file():
        pytest.skip('The archived Figure 2 extraction is absent')
    actual = extract(paper)
    explicit = extract(paper, figure=2)
    with np.load(archive, allow_pickle=False) as expected:
        assert tuple(actual) == tuple(explicit) == tuple(expected.files)
        for key, value in actual.items():
            np.testing.assert_array_equal(value, explicit[key])
            if key == 'paper':
                np.testing.assert_array_equal(value, expected[key])
            else:
                # np.polyfit may differ at roundoff across NumPy builds.
                np.testing.assert_allclose(value, expected[key], rtol=0, atol=2e-14)
    assert actual['time'] == .1 and actual['paper'] == PAPER


def test_figure3_extracts_switch_on_particles_and_continuous_comparison_strokes(paper):
    data = extract(paper, figure=3)
    assert set(data) == {'x', 'time', 'paper', 'figure', *FIELDS, *(f'line_{key}' for key in FIELDS)}
    assert data['paper'] == PAPER and data['time'] == .15 and data['figure'] == 3
    x = data['x']
    assert x.shape == (800,) and np.all(np.diff(x) > 0)
    np.testing.assert_allclose(x[[0, -1]], [-.49961503, .49788895], rtol=0, atol=1e-7)
    assert np.polyfit(np.arange(100), x[:100], 1)[0] == pytest.approx(.00075, abs=2e-7)
    assert np.polyfit(np.arange(15), x[-15:], 1)[0] == pytest.approx(.00375, abs=1.5e-5)
    initial = ((1., .2), (1., .1), (0., 0.), (0., 0.), (1., 0.), (1.5, .75))
    for key, vertices, endpoints in zip(FIELDS, (12, 11, 11, 11, 11, 12), initial):
        dots = data[key]
        assert dots.shape == x.shape and np.all(np.isfinite(dots))
        line = data[f'line_{key}']
        assert line.shape == (2, vertices) and np.all(np.isfinite(line))
        assert line[0, 0] < -.5 < .5 < line[0, -1]
        assert np.min(np.diff(line[0])) == 0.  # Keep the vertical parts of discontinuities.
        np.testing.assert_allclose(dots[[0, -1]], endpoints, rtol=0, atol=2e-4)
        np.testing.assert_allclose(line[1, [0, -1]], endpoints, rtol=0, atol=2e-4)
    assert np.max(np.abs(data['p'] - (2 / 3) * data['rho'] * data['u'])) < .0006
