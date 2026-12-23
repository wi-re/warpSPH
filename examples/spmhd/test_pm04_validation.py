"""Saved-profile tests, including vertical strokes and wrong-run rejection."""
import json

import numpy as np
import pytest

from pm04_figure import FIELDS, PAPER, extract
from validate_pm04 import GRID, compare, loadFigure, validate


def case(tmp_path):
    x = np.linspace(-.499, .499, 804)
    fields = {k: 1. + x for k in FIELDS}
    fields['p'] = fields['rho'] * fields['u']
    lines = {'line_' + k: np.array([[-.55, 0., 0., .55], [1., 1., 2., 2.]]) for k in FIELDS}
    np.savez(tmp_path / 'figure.npz', x=x, **fields, **lines, time=.1, paper=PAPER)
    np.savez(tmp_path / 'profile.npz', x=x, **fields, time=.1, Bx=np.full_like(x, .75))
    row = dict(case='pm04-figure2', count=804, nominal=804, time=.1, paper=PAPER, steps=1,
               dtype='torch.float64', courant=.8, fixedError=0., bxError=0., energyResidual=0.,
               impulseResidual=[0., 0., 0.], minima=dict(rho=.5, h=.001, gap=.001, u=.5, p=.25))
    (tmp_path / 'metrics.json').write_text(json.dumps(row))
    return loadFigure(tmp_path / 'figure.npz')


def test_separate_solid_curve_and_marker_scores(tmp_path):
    figure = case(tmp_path)
    result, checks = validate(tmp_path, figure)
    assert all(checks.values())
    assert result['particles']['x']['maximum'] == 0
    target = np.where(GRID < 0., 1., 2.)
    assert result['solid']['rho']['mae'] == pytest.approx(np.abs(1. + GRID - target).mean())
    assert result['dots']['rho']['maximum'] == 0


def test_recompute_profile_and_reject_wrong_control(tmp_path):
    figure = case(tmp_path)
    figure['vy'] += .2
    _, checks = validate(tmp_path, figure)
    assert not checks['vy mean']
    path = tmp_path / 'metrics.json'
    row = json.loads(path.read_text())
    row.update(energyResidual=.1, impulseResidual=[0., 0., -.02])
    path.write_text(json.dumps(row))
    _, checks = validate(tmp_path, figure)
    assert not checks['energy budget'] and not checks['impulse budget']
    row['courant'] = .4
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='baseline'):
        validate(tmp_path, figure)


def test_refuse_crossing_and_unknown_pdf(tmp_path):
    figure = case(tmp_path)
    profile = dict(figure, x=figure['x'][::-1])
    with pytest.raises(ValueError, match='ordered'):
        compare(profile, figure)
    with pytest.raises(ValueError, match='SHA-256'):
        extract(tmp_path / 'figure.npz')
