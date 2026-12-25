"""Verify the replay tool using tiny synthetic accepted-state records."""

from dataclasses import asdict, replace
import json

import numpy as np
import pytest

import nd21_2d_replay as diagnostic
from nd21_2d_reference import CLOCKS, HISTORY, VORTEX
from warpSPH.systems.nd21_2d import nd21Config2D


@pytest.fixture
def archive(tmp_path):
    deck = replace(VORTEX, end=.2, interval=.1)
    root = tmp_path / 'diagnostic'
    root.mkdir()
    (root / 'case.json').write_text(json.dumps(asdict(deck)))
    outputs = np.array([0, 3, 5])
    times = np.array([0., 0., .05, .1, .1 + .05, .2])
    particleCount = 2
    raw = np.zeros((len(times), len(CLOCKS) + particleCount * len(HISTORY)), dtype='<f8')
    raw[:, 0] = times
    raw[:-1, 1] = np.diff(times)
    raw[:, 2:len(CLOCKS)] = 1.
    fields = raw[:, len(CLOCKS):].reshape(len(times), len(HISTORY), particleCount)
    for key in ('m', 'rho', 'h', 'u', 'gradh'):
        fields[:, HISTORY.index(key), :] = 1.
    fields[:, HISTORY.index('alphaB'), :] = .1
    fields[:, HISTORY.index('x'), :] = [-.25, .25]
    for k in ('vx', 'dvx'):
        fields[:, HISTORY.index(k), :] = np.arange(len(times))[:, None] * .01
    raw.tofile(root / 'accepted.bin')
    np.savez(root / 'dumps.npz', step=outputs, time=times[outputs])
    return deck, tmp_path


def test_replay_all_steps_restores_each_reference_row(archive, monkeypatch):
    deck, root = archive
    config = replace(nd21Config2D(deck.name), endTime=deck.end, outputInterval=deck.interval)
    binary, n, outputs = diagnostic.readTrace(root, deck)
    assert not binary.flags.writeable and n == 2

    def makeSystem(i):
        row = diagnostic.referenceRow(binary, i, n, config)
        return diagnostic.restoreSystem(row, i, outputs, config)

    seen = []

    def step(system, config):
        i = system.step
        seen.append(i)
        # The previous replay deliberately changed velocity. Each call must
        # still receive the original state and rates of this reference row.
        np.testing.assert_array_equal(system.state.v[:, 0], [i * .01] * n)
        np.testing.assert_array_equal(system.rates.dv[:, 0], [i * .01] * n)
        expected = makeSystem(i+1)
        state = replace(expected.state, v=expected.state.v + .001)
        return replace(expected, state=state, finished=i+1 == outputs[-1])

    monkeypatch.setitem(diagnostic.CASES, 'fixture', deck)
    monkeypatch.setattr(diagnostic, 'sampleND21', lambda case, options: (makeSystem(0).state, options))
    monkeypatch.setattr(diagnostic, 'initializeND21', lambda state, options: makeSystem(0))
    monkeypatch.setattr(diagnostic, 'nd21Step', step)
    result = diagnostic.replay('fixture', root, allSteps=True)
    assert result['allSteps'] and result['steps'] == 5 and seen == list(range(5))
    assert result['peak']['state']['peak'] == pytest.approx(.001)
    json.dumps(result, allow_nan=False)


def test_replay_selection_and_periodic_state_metric():
    times = np.r_[0., np.linspace(0., 1., 101)]
    sourceSteps = diagnostic.transitions(times, sourceSteps=[42])
    assert 42 in sourceSteps
    assert set(range(91, 101)) <= set(sourceSteps)
    assert all(isinstance(i, int) for i in sourceSteps)
    with pytest.raises(ValueError, match='source steps'):
        diagnostic.transitions(times, sourceSteps=[101])

    config = nd21Config2D('morstang')
    expected = {'x': np.array([-.25, .25]), 'y': np.array([.25, -.25])}
    actual = {'x': expected['x'].copy(), 'y': expected['y'].copy()}
    actual['x'][0] += 1.
    actual['y'][1] -= 1.
    assert diagnostic.compare(actual, expected, config)['state']['x']['peak'] == 0.
    assert diagnostic.compare(actual, expected, config)['state']['y']['peak'] == 0.
