"""No-advance input checkpoint tests, plus a tiny matched stepping fixture."""

from dataclasses import replace
from pathlib import Path
import shutil

import h5py
import pytest
import torch

from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase
from warpSPH.io.checkpointControl import CONTROL_ATTRS
from warpSPH.runner import run


def options(**overrides):
    return dict(nx=16, device='cpu', execution='eager', nSteps=0, quiet=True,
                params={'shuffleIters': 0, 'shuffleSeed': 42}) | overrides


@pytest.fixture(scope='module')
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp('checkpoint-control')
    result = run(tgvWeaklyCompressibleCase, **options(
        store=True, resumeStepOffset=7, exportRoot=str(root)))
    assert result.nSteps == 0
    return Path(result.exportPath) / 'trajectory/initialState.h5'


def copyCheckpoint(source, target):
    shutil.copyfile(source, target)
    return str(target)


def test_initial_checkpoint_metadata_and_saved_controls(checkpoint, tmp_path):
    path = copyCheckpoint(checkpoint, tmp_path / 'renamed.h5')
    expectedDt = .0005
    with h5py.File(path, 'r+') as file:
        assert file.attrs['completedSteps'] == file.attrs['frame_num'] == 7
        assert file.attrs['time'] == 0
        assert file.attrs['nextDt'] == .001
        file.attrs['nextDt'] = expectedDt
    for offset in (0, 7):
        result = run(tgvWeaklyCompressibleCase, **options(resumeFrom=path, resumeStepOffset=offset))
        assert result.ctx.spec.resumeStepOffset == 7
        assert result.trajectory[0]['step'] == 6
        assert float(result.ctx.config.dt) == float(torch.tensor(expectedDt, dtype=result.ctx.dtype))


def test_legacy_checkpoint_uses_caller_offset_and_setup_dt(checkpoint, tmp_path):
    path = copyCheckpoint(checkpoint, tmp_path / 'legacy.h5')
    with h5py.File(path, 'r+') as file:
        for key in CONTROL_ATTRS - {'scheme', 'time'}:
            if key in file.attrs:
                del file.attrs[key]
        del file['state'].attrs['UIDcounter']
    result = run(tgvWeaklyCompressibleCase, **options(resumeFrom=path, resumeStepOffset=3))
    assert result.trajectory[0]['step'] == 2
    assert result.ctx.spec.resumeStepOffset == 3
    assert int(result.state.state.UIDcounter) > int(result.state.state.UIDs.max())
    assert float(result.ctx.config.dt) == float(torch.tensor(.001, dtype=result.ctx.dtype))


@pytest.mark.parametrize('particle_order', ['input', 'morton'])
@pytest.mark.parametrize(('marker', 'family'), [
    ('projectionRowChunkCheckpointVersion', 'Projection'),
    ('deltaRowChunkCheckpointVersion', 'Delta'),
    ('rowChunkCheckpointVersion', 'Driven SPH'),
])
def test_flat_restart_rejects_native_chunk_format_before_state_decode(tmp_path, particle_order, marker, family):
    path = tmp_path / 'owned-rows.h5'
    with h5py.File(path, 'w') as file:
        file.attrs[marker] = 1
    with pytest.raises(NotImplementedError, match=f'{family} chunk checkpoints require an explicit chunked target'):
        run(tgvWeaklyCompressibleCase, **options(resumeFrom=str(path), particleOrder=particle_order))


@pytest.mark.parametrize(('attr', 'value', 'message'), [
    ('scheme', 'other', 'checkpoint scheme'),
    ('time', -1., 'checkpoint time'),
    ('nextDt', 0., 'checkpoint nextDt'),
    ('particlePrecision', 'other', 'checkpoint precision'),
    ('checkpointIntegrator', 'other', 'checkpoint integrator'),
    ('checkpointResolution', 12, 'checkpoint sampling'),
    ('completedSteps', 1.5, 'checkpoint completed-step offset'),
])
def test_rejects_invalid_checkpoint_controls(checkpoint, tmp_path, attr, value, message):
    path = copyCheckpoint(checkpoint, tmp_path / 'invalid.h5')
    with h5py.File(path, 'r+') as file:
        file.attrs[attr] = value
    with pytest.raises(ValueError, match=message):
        run(tgvWeaklyCompressibleCase, **options(resumeFrom=path))


def test_rejects_wrong_offset_and_particle_identity(checkpoint, tmp_path):
    with pytest.raises(ValueError, match='checkpoint completed-step offset'):
        run(tgvWeaklyCompressibleCase, **options(resumeFrom=str(checkpoint), resumeStepOffset=6))
    path = copyCheckpoint(checkpoint, tmp_path / 'duplicate.h5')
    with h5py.File(path, 'r+') as file:
        uids = file['state/UIDs']
        uids[1] = uids[0]
    with pytest.raises(ValueError, match='unique nonnegative particle UIDs'):
        run(tgvWeaklyCompressibleCase, **options(resumeFrom=path))
    with h5py.File(path, 'r+') as file:
        del file['state/UIDs']
    with pytest.raises(ValueError, match='checkpoint is missing particle UIDs'):
        run(tgvWeaklyCompressibleCase, **options(resumeFrom=path))


def test_input_checkpoint_accepts_an_evolved_particle_count(checkpoint, tmp_path):
    path = copyCheckpoint(checkpoint, tmp_path / 'smaller.h5')
    with h5py.File(path, 'r+') as file:
        state = file['state']
        count = len(state['UIDs'])
        for name in list(state):
            if state[name].shape[:1] == (count,):
                values = state[name][:-1]
                del state[name]
                state[name] = values
    result = run(tgvWeaklyCompressibleCase, **options(resumeFrom=path))
    assert len(result.state.state.UIDs) == count - 1


def test_case_extra_data_cannot_replace_restart_controls(tmp_path):
    case = replace(tgvWeaklyCompressibleCase, extraData=lambda ctx, state: {'completedSteps': 9})
    with pytest.raises(ValueError, match='reserved restart metadata'):
        run(case, **options(store=True, exportRoot=str(tmp_path)))
    assert not list(tmp_path.rglob('initialState.h5'))


def test_wave_restart_checks_integrated_field_shape(tmp_path):
    from warpSPH.cases.demos.waveEquation import waveEquationCase

    source = run(waveEquationCase, **options(store=True, exportRoot=str(tmp_path)))
    path = str(Path(source.exportPath) / 'trajectory/initialState.h5')
    restored = run(waveEquationCase, **options(resumeFrom=path))
    torch.testing.assert_close(restored.state.state.u, source.state.state.u, rtol=0, atol=0)
    with h5py.File(path, 'r+') as file:
        wrong = file['state/u'][:][:-1]
        del file['state/u']
        file['state/u'] = wrong
    with pytest.raises(ValueError, match='checkpoint u shape'):
        run(waveEquationCase, **options(resumeFrom=path))


def test_exhausted_adaptive_resume_limit_does_not_advance(checkpoint, tmp_path):
    path = copyCheckpoint(checkpoint, tmp_path / 'accepted.h5')
    with h5py.File(path, 'r+') as file:
        file.attrs['time'] = float(torch.tensor(.003, dtype=torch.float32))
    for endpoint in (.003, .0025):
        result = run(tgvWeaklyCompressibleCase, **options(resumeFrom=path, tLimit=endpoint, nSteps=None))
        assert not result.diverged and result.nSteps == 0


def test_fixed_resume_duration_counts_remaining_whole_steps(tmp_path, capsys):
    # Dyadic times make exact landing distinguishable from ordinary roundoff.
    dt = .0009765625
    case = replace(tgvWeaklyCompressibleCase, timestep=None)
    opts = options(params={'shuffleIters': 0, 'shuffleSeed': 42, 'targetDt': dt})
    prefix = run(case, **(opts | dict(nSteps=3, store=True, exportRoot=str(tmp_path))))
    path = str(Path(prefix.exportPath) / 'trajectory/finalState.h5')
    for target, steps, final in ((6, None, 6), (7.5, None, 7), (3, 1, 4)):
        result = run(case, **(opts | dict(nSteps=steps, tLimit=target * dt, resumeFrom=path, quiet=False)))
        assert not result.diverged
        assert result.nSteps == final - 3
        assert float(result.state.t) == final * dt
        duration = next(line for line in capsys.readouterr().out.splitlines() if line.strip().startswith('duration'))
        assert f'{final - 3} resumed steps' in duration
        assert ('time limit t =' in duration) is (steps is None)


def test_adaptive_input_split_restores_middle_and_final_accepted_state(tmp_path):
    # Tiny deterministic control, with one scalar adaptive policy and no media.
    def nextDt(ctx, state):
        return ctx.config.dt * 1.15

    case = replace(tgvWeaklyCompressibleCase, timestep=nextDt)

    def simulate(label, steps, resume=None):
        return run(case, **options(nSteps=steps, resumeFrom=resume, store=True, storeInterval=1,
                                   exportRoot=str(tmp_path / label)))

    full = simulate('full', 5)
    prefix = simulate('prefix', 3)
    folder = Path(prefix.exportPath) / 'trajectory'
    for name, complete, frame in (('state_0001', 2, 1), ('finalState', 3, 3)):
        checkpoint = folder / f'{name}.h5'
        with h5py.File(checkpoint) as file:
            assert (file.attrs['completedSteps'], file.attrs['frame_num']) == (complete, frame)
            assert file.attrs['time'] == full.trajectory[complete]['t']
            assert file.attrs['nextDt'] > .001
        resumed = simulate(name, 5 - complete, str(checkpoint))
        assert not resumed.diverged
        assert [row['step'] for row in resumed.trajectory] == list(range(complete - 1, 5))
        assert [row['t'] for row in resumed.trajectory] == [row['t'] for row in full.trajectory[complete:]]
        assert float(resumed.ctx.config.dt) == float(full.ctx.config.dt)
        for key in ('positions', 'velocities', 'densities', 'UIDs'):
            value = getattr(full.state.state, key)
            expected = getattr(resumed.state.state, key)
            torch.testing.assert_close(value, expected, rtol=1e-6, atol=5e-8)
