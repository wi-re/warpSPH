from dataclasses import replace
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from warpSPH.runner import CaseSpec
from warpSPH.runner import runner
from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase


@pytest.mark.parametrize('interval', [0, -1., float('inf'), float('nan'), '1', True, 1j])
def test_invalid_trajectory_intervals_fail(interval):
    with pytest.raises(ValueError, match='exportInterval must be finite and positive'):
        runner._TrajectoryCadence(interval, 0., torch.float32)


@pytest.mark.parametrize(('start', 'offset', 'times', 'expected'), [
    (0., 0, [.004, .007, .013, .016, .018, .023, .038, .048], [0, 2, 5, 6, 7]),
    (.016, 5, [.017, .018, .021, .022, .024], [5, 7, 9]),
    (0., 0, [], []),
])
def test_trajectory_uses_accepted_time_and_preserves_frame_keys(tmp_path, start, offset, times, expected):
    cadence = runner._TrajectoryCadence(.01, start, torch.float64)
    spec = CaseSpec(store=True, storeMode='trajectory')
    ctx = SimpleNamespace(scratch={'trajectoryFrames': 0}, config=None, schemeConfig=None)
    case = SimpleNamespace(extraData=None, extraFields=(), trajectoryData=None)
    particles = SimpleNamespace(positions=torch.zeros(2, 2), velocities=torch.zeros(2, 2),
                                densities=torch.ones(2))
    # Output receives the accepted host time directly. The device value is
    # deliberately unused so the fixture detects a second clock read.
    state = SimpleNamespace(t=None, state=particles)
    step = SimpleNamespace(state=state, stages=())
    with h5py.File(tmp_path / 'trajectory.h5', 'w') as file:
        groups = tuple(file.create_group(name) for name in (
            'positions', 'velocities', 'densities', 'times', 'rigidBodyTrajectories'))
        for index, time in enumerate(times, start=offset):
            runner._plotAndStore(ctx, case, spec, state, step, index, {}, groups, cadence,
                                 acceptedTime=time, final=index == offset + len(times) - 1)
        keys = [f'frame_{index:05d}' for index in expected]
        for group in groups:
            assert list(group) == keys
        assert [file['times'][key][0] for key in keys] == [times[i - offset] for i in expected]
    assert ctx.scratch['trajectoryFrames'] == len(expected)


@pytest.mark.parametrize(('dtype', 'clock'), [(torch.float32, np.float32), (torch.float16, np.float16)])
def test_precision_rounded_grid_time_advances_without_an_extra_frame(dtype, clock):
    cadence = runner._TrajectoryCadence(.21, 0., dtype)
    times = [float(clock(time)) for time in (.1, .21, .22, .42, .43)]
    assert [i for i, time in enumerate(times) if cadence.due(i, time, final=False)] == [0, 1, 3]


def test_large_jump_and_small_interval_do_not_duplicate_frames_or_require_looping():
    cadence = runner._TrajectoryCadence(1e-200, 0., torch.float32)
    clocks = [0.02, 0.02, 1.0, 1.0, 1.2]
    assert [i for i, t in enumerate(clocks) if cadence.due(i, t, final=i == 4)] == [0, 2, 4]


def test_remote_estimate_does_not_select_step_stride_without_interval_mutation():
    ctx = SimpleNamespace(spec=CaseSpec(exportInterval=.01), config=SimpleNamespace(dt=.004),
                          scratch={'_remote_export_stride': 2})
    assert runner._legacyRemoteStride(ctx, .01) is None
    # A non-Remote mutation still uses the accepted time grid.
    ctx.spec.exportInterval = .016
    assert runner._legacyRemoteStride(ctx, .01) is None
    # The existing Remote explicit-step protocol uses nextafter to keep int()
    # from rounding down. Its frame numbers still use the old index modulo.
    ctx.spec.exportInterval = np.nextafter(.004 * 2, np.inf)
    stride = runner._legacyRemoteStride(ctx, .01)
    assert stride == 2
    cadence = runner._TrajectoryCadence(ctx.spec.exportInterval, .004, torch.float64, stride)
    clocks = [.005, .020, .021, .024, .025]
    assert [i for i, time in enumerate(clocks, 5) if cadence.due(i, time, final=i == 9)] == [6, 8, 9]


def test_flat_cli_rejects_invalid_trajectory_interval_before_output(tmp_path):
    manifest = tmp_path / 'invalid.json'
    result = subprocess.run([sys.executable, '-m', 'warpSPHRun', 'tgv-wc', '--device', 'cpu',
                             '--store', '--storeMode', 'trajectory', '--exportInterval', '0',
                             '--checkConfig', '--saveResolvedConfig', str(manifest)],
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert 'exportInterval' in result.stderr
    assert not manifest.exists()


def test_public_run_records_adaptive_trajectory_times(tmp_path):
    dt_after_step = iter((.003, .006, .003, .002, .005, .015, .01, .01))
    case = replace(tgvWeaklyCompressibleCase, timestep=lambda ctx, state: next(dt_after_step))
    result = runner.run(case, device='cpu', nx=16, nSteps=8,
                        params={'targetDt': .004, 'shuffleIters': 0},
                        store=True, storeMode='trajectory', exportInterval=.01, exportRoot=str(tmp_path),
                        plot=False, video=False, progress=True, quiet=True)
    assert result.nSteps == 8 and not result.diverged
    accepted = result.series('t')[-result.nSteps:]
    np.testing.assert_allclose(accepted, [.004, .007, .013, .016, .018, .023, .038, .048], rtol=1e-6)
    keys = [f'frame_{index:05d}' for index in (0, 2, 5, 6, 7)]
    with h5py.File(result.exportPath + '/trajectory.h5', 'r') as file:
        assert list(file['times']) == keys
        np.testing.assert_array_equal([file['times'][key][0] for key in keys], accepted[[0, 2, 5, 6, 7]])
        assert file.attrs['exportCadence'] == 'accepted-time'
        assert file.attrs['initialCompletedStep'] == 0 and file.attrs['time'] == 0.
