import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import h5py
import pytest
import torch

from scripts import record_solver_gallery as recorder
from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase


@pytest.mark.parametrize('failed', [False, True])
def test_recorder_only_publishes_accepted_states(monkeypatch, tmp_path, failed):
    events = []

    class Publisher:
        id = 'fixture'
        info = {'endpoint': 'fixture'}

        def __init__(self, *args, **kwargs):
            pass

        def initial_state(self, ctx, state):
            events.append(('publisher initial', state.t))

        def post_step(self, ctx, state, step):
            events.append(('publisher step', step, state.t))

        def finish(self, ctx, state, step):
            events.append(('publisher finish', step, state.t))

        def close(self, status, message=''):
            events.append(('publisher close', status))

    def state(t):
        vector = torch.tensor([[t, 0.]])
        particles = SimpleNamespace(positions=vector, velocities=vector, densities=torch.ones(1),
                                    pressures=torch.ones(1), supports=torch.ones(1), masses=torch.ones(1),
                                    UIDs=torch.tensor([17]), kinds=torch.zeros(1, dtype=int))
        return SimpleNamespace(t=t, state=particles)

    def extra(ctx, state):
        events.append(('case extra data', state.t))
        return {'old': 'metadata'}

    case = replace(tgvWeaklyCompressibleCase, extraData=extra,
                   postStep=lambda ctx, state, step: events.append(('case post', step, state.t)),
                   acceptedStep=lambda ctx, state, step: events.append(('case accepted', step, state.t)))

    def run(recorded_case, **settings):
        assert settings['plotBackend'] == 'vispy' and settings['video'] and settings['progress']
        assert settings['velocityAlarmPlotInterval'] == 1 and settings['stallProgress'] == 1e-3
        assert recorded_case.postStep is case.postStep
        domain = SimpleNamespace(min=torch.zeros(2), max=torch.ones(2), periodic=torch.ones(2, dtype=bool))
        ctx = SimpleNamespace(config=SimpleNamespace(domain=domain), readTime=lambda s: s.t,
                              spec=SimpleNamespace(save=lambda path: None), scheme='deltaSPH')
        assert recorded_case.extraData(ctx, state(0.)) == {'old': 'metadata'}
        first, last = state(0.01), state(0.02)
        recorded_case.postStep(ctx, first, 0)
        recorded_case.acceptedStep(ctx, first, 1)
        recorded_case.postStep(ctx, last, 1)
        if not failed:
            recorded_case.acceptedStep(ctx, last, 2)
        return SimpleNamespace(ctx=ctx, state=last, nSteps=1 if failed else 2, wallTime=1.,
                               diverged=False, stopReason='velocity alarm' if failed else None,
                               velocityAlarms=[], trajectory=[])

    root = tmp_path / 'recording'
    monkeypatch.setattr(sys, 'argv', [recorder.__file__, '--case', 'tgv', '--output', str(root)])
    monkeypatch.setattr('warpSPHBootstrap.bootstrap', lambda **kwargs: None)
    monkeypatch.setattr('warpSPH.runner.run', run)
    monkeypatch.setattr(recorder, '_case_defaults', lambda name: (case, 32, 0.02))
    monkeypatch.setitem(sys.modules, 'warpsph_remote.publisher', SimpleNamespace(SimulationPublisher=Publisher))

    if failed:
        with pytest.raises(RuntimeError, match='velocity alarm'):
            recorder.main()
    else:
        recorder.main()

    expected_times = [0.01] if failed else [0.01, 0.02]
    with h5py.File(root / 'trajectory.h5') as trajectory:
        assert bool(trajectory.attrs['completed']) is not failed
        assert trajectory['time'][...].tolist() == expected_times
    assert json.loads((root / 'summary.json').read_text())['finalTime'] == expected_times[-1]
    assert events == [
        ('case extra data', 0.), ('publisher initial', 0.),
        ('case post', 0, 0.01), ('case accepted', 1, 0.01), ('publisher step', 1, 0.01),
        ('case post', 1, 0.02),
    ] + ([('publisher close', 'failed')] if failed else [
        ('case accepted', 2, 0.02), ('publisher step', 2, 0.02),
        ('publisher finish', 2, 0.02), ('publisher close', 'completed'),
    ])
