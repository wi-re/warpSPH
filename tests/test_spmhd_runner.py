"""Short integration fixtures for registered magnetic cases on CUDA."""
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from warpSPHCore import get_torch_precision
from warpSPH.cases.magnetic.spmhd import caseForPreset
from warpSPH.runner import run
from warpSPH.runner.configuration import executionConfiguration


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires a CUDA device')
@pytest.mark.parametrize('preset', ['mshk1', 'ot16', 'seed16'])
def test_graph_and_eager_publish_the_same_accepted_steps(tmp_path, preset):
    case = caseForPreset(preset)
    observations = []
    saved_rates = {}

    def accepted(ctx, system, step):
        clock = ctx.scratch['stepObservation']
        assert step == clock['step']
        assert ctx.readTime(system) == clock['time']
        assert ctx.config.dt == clock['dt']
        assert ctx.scratch['lastStageUpdate'] is system.rates
        if step == 3:
            saved_rates[step] = system.rates.dbdt.clone()
        observations.append((step, clock['time'], clock['outputDue']))

    observed = replace(case, acceptedStep=accepted)
    options = dict(params={'preset': preset}, precision=str(get_torch_precision()).split('.')[-1],
                   nSteps=4, quiet=True, progress=True, plot=False, video=False,
                   exportRoot=str(tmp_path), velocityAlarmPlotInterval=1, stallProgress=1.e-3)
    native = run(observed, execution='graph', store=True, storeMode='trajectory', **options)
    assert native.nSteps == 4 and not native.diverged
    for metric in ('minPressure', 'minDensity', 'minEnergy'):
        assert np.all(native.series(metric) > 0.)
    graph = executionConfiguration(native.ctx)['wholeStep']
    assert graph['acceptedReplays'] == graph['replayLaunches'] == 4
    assert graph['captures'] == 1
    records = observations[:]
    assert len(records) == 4
    assert (records[0][1] == 0.) == (preset != 'seed16')
    assert all(a[1] < b[1] for a, b in zip(records, records[1:]))
    with h5py.File(Path(native.exportPath)/'trajectory.h5') as file:
        assert file.attrs['exportCadence'] == 'device-output-clock'
        assert set(file['field']) == {f'frame_{i:05d}' for i, _, due in records if due or i == 4}
        for key in ('field', 'cleaning', 'densities', 'positions', 'velocities'):
            np.testing.assert_array_equal(file[key]['frame_00004'][()], getattr(native.state.state, key).cpu().numpy())

    observations.clear()
    eager = run(observed, execution='eager', store=True, storeMode='states', **options)
    with h5py.File(Path(eager.exportPath)/'trajectory'/'state_0004.h5') as file:
        assert file.attrs['completedSteps'] == 4
        assert 'field' in file['stages/stage_1/aux/0_state']
        np.testing.assert_array_equal(file['stages/stage_0/dbdt'][()], saved_rates[3].cpu().numpy())
        np.testing.assert_array_equal(file['stages/stage_1/dbdt'][()], eager.state.rates.dbdt.cpu().numpy())
    assert not eager.diverged and observations == records
    assert not executionConfiguration(eager.ctx)['wholeStep']['admitted']
    for name in ('positions', 'velocities', 'densities', 'field', 'internalEnergies', 'cleaning'):
        torch.testing.assert_close(getattr(native.state.state, name), getattr(eager.state.state, name),
                                   rtol=0., atol=0.)
    for name in ('dvdt', 'dbdt', 'drhodt', 'dudt', 'divergence'):
        torch.testing.assert_close(getattr(native.state.rates, name), getattr(eager.state.rates, name),
                                   rtol=0., atol=0.)
