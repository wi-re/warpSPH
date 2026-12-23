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


def test_switch_on_width_rejects_missing_or_ambiguous_front():
    from validate_pm04 import fastShock

    x = np.linspace(-.5, .5, 1001)
    figure = dict(line_By=np.array([[-.5, .35, .35, .5], [1., 1., 0., 0.]]))
    field = np.clip((.36 - x) / .02, 0., 1.)
    result = fastShock(dict(x=x, By=field), figure)
    assert result['midpoint'] == pytest.approx(.35)
    assert result['width'] == pytest.approx(.016)
    assert result['ripple'] == 0.
    assert fastShock(dict(x=x, By=field * .7), figure)['width'] is None
    field[(x > .39) & (x < .4)] = .55
    assert fastShock(dict(x=x, By=field), figure)['width'] is None


def test_figure3_rejects_wrong_time_normal_field_and_switch(tmp_path):
    x = np.linspace(-.499, .499, 800)
    fields = {k: 1. + x for k in FIELDS}
    fields['p'] = (2. / 3.) * fields['rho'] * fields['u']
    lines = {'line_' + k: np.array([[-.55, .35, .35, .55], [1., 1., .2, .2]]) for k in FIELDS}
    np.savez(tmp_path / 'figure.npz', x=x, **fields, **lines, figure=3, time=.15, paper=PAPER)
    figure = loadFigure(tmp_path / 'figure.npz')
    row = dict(case='pm04-figure3', count=800, nominal=800, time=.15, paper=PAPER, steps=1,
               dtype='torch.float64', figure=3, gamma=5. / 3., courant=.8, fixedError=0., bxError=0., energyResidual=0.,
               impulseResidual=[0., 0., 0.], minima=dict(rho=.5, h=.001, gap=.001, u=.5, p=.25))
    metrics = tmp_path / 'metrics.json'
    metrics.write_text(json.dumps(row))
    for end, bx, message in ((.1, 1., 'time'), (.15, .75, 'normal field')):
        np.savez(tmp_path / 'profile.npz', x=x, **fields, time=end, Bx=np.full_like(x, bx))
        with pytest.raises(ValueError, match=message):
            validate(tmp_path, figure)
    np.savez(tmp_path / 'profile.npz', x=x, **fields, time=.15, Bx=np.ones_like(x))
    assert all(validate(tmp_path, figure)[1].values())
    for control in (dict(dissipation='constant-0.5'), dict(case='pm04-figure3-midpoint-placement'),
                    dict(case='pm04-figure3-wide-start'), dict(courant=.4)):
        metrics.write_text(json.dumps(dict(row, **control)))
        with pytest.raises(ValueError, match='baseline'):
            validate(tmp_path, figure)
        assert all(validate(tmp_path, figure, diagnostic=True)[1].values())
    metrics.write_text(json.dumps(dict(row, figure=2)))
    with pytest.raises(ValueError, match='Figure 3'):
        validate(tmp_path, figure, diagnostic=True)


def test_stopped_run_cannot_qualify_even_if_an_endpoint_exists(tmp_path):
    figure = case(tmp_path)
    abort = dict(steps=12, time=.015, reason='lost particle order')
    (tmp_path / 'aborted_metrics.json').write_text(json.dumps(abort))
    with pytest.raises(ValueError, match='lost particle order'):
        validate(tmp_path, figure)


def test_refinement_requires_matched_settings_and_every_field(tmp_path):
    from validate_pm04 import refinement

    figure = case(tmp_path)
    row = json.loads((tmp_path / 'metrics.json').read_text())
    directories = []
    for count, offset in ((402, .2), (804, .1), (1608, .05)):
        directory = tmp_path / str(count)
        directory.mkdir()
        directories.append(directory)
        x = np.linspace(-.499, .499, count)
        values = {k: np.ones_like(x) + offset for k in FIELDS}
        values['p'] = values['rho'] * values['u']
        for key in FIELDS:
            figure['line_' + key][1] = 1.
        np.savez(directory / 'profile.npz', x=x, **values, time=.1, Bx=np.full_like(x, .75))
        (directory / 'metrics.json').write_text(json.dumps(dict(row, count=count, nominal=count)))
    series, checks = refinement(directories, figure)
    assert all(checks.values())
    assert [item['vx'] for item in series] == pytest.approx([.2, .1, .05])
    figure['line_vy'][1] = 1.3
    _, checks = refinement(directories, figure)
    assert not checks['vy solid-line MAE decreases']
    (directories[1] / 'metrics.json').write_text(json.dumps(dict(row, courant=.4)))
    with pytest.raises(ValueError, match='matched'):
        refinement(directories, figure)
