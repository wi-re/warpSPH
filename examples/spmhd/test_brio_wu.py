"""Static checks for the Brio–Wu initializer and the spatial comparison."""
import numpy as np
import pytest
import torch

from brio_wu import END, loadReference, parseArgs, positiveState, profileErrors, runBrioWu
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.sample.brioWuSPMHD import brioWuSPMHD


def test_brio_wu_starts_from_summed_density():
    nx = 64
    model = SPMHDConfig(gamma=2.)
    system, config, _ = brioWuSPMHD(nx, model=model)
    state = system.state
    x = state.positions[:, 0]
    assert system.adjacency is not None and system.t == 0
    torch.testing.assert_close(x, (torch.arange(2 * nx).to(x) + 0.5) / nx - 1)
    torch.testing.assert_close(state.supports, x.new_full(x.shape, 4 * config.dx))
    torch.testing.assert_close(state.masses[:nx], 8 * state.masses[nx:])
    # In each plateau, reflection takes the central transition to the seam.
    rho = state.densities.reshape(2, nx)
    torch.testing.assert_close(rho, rho.flip(1))
    torch.testing.assert_close(rho[:, nx // 2], x.new_tensor([1., 0.125]))
    assert rho[0, -1] < 1. and rho[1, 0] > 0.125

    pressure, _ = positiveState(state, model, system.t)
    torch.testing.assert_close(pressure, torch.where(x < 0, 1., 0.1).to(x))
    field = state.magneticField
    torch.testing.assert_close(field[:, 0], x.new_full(x.shape, 0.75))
    torch.testing.assert_close(field[:, 1], torch.where(x < 0, 1., -1.).to(x))
    torch.testing.assert_close(field[:, 2], torch.zeros_like(x))
    assert state.velocities.count_nonzero() == state.cleaning.count_nonzero() == 0


def referenceData():
    x = (np.arange(128) + 0.5) / 128 - 0.5
    left = x < 0
    return dict(x=x, time=END, gamma=2., mu=1., rho=np.where(left, 1., 0.125),
                vx=np.zeros_like(x), vy=np.zeros_like(x), p=np.where(left, 1., 0.1),
                Bx=np.full_like(x, 0.75), By=np.where(left, 1., -1.))


def test_brio_wu_reference_comparison_uses_physical_space(tmp_path):
    path = tmp_path / 'reference.npz'
    np.savez(path, **referenceData())
    reference = loadReference(path)
    # Uneven particle sampling of a linear velocity profile. The errors are
    # weighted by the spatial reference grid, regardless of particle sampling.
    x = np.array([-0.51, -0.24, -0.07, -0.06, 0., 0.12, 0.51])
    particle = dict(x=x, **{key: np.interp(x, reference['x'], values)
                           for key, values in reference.items() if key != 'x'})
    particle['vx'] = x
    exact = reference['x']
    errors = profileErrors(particle, reference)
    assert errors['vx']['mae'] == pytest.approx(np.mean(np.abs(exact)))
    assert errors['vx']['rms'] == pytest.approx(np.sqrt(np.mean(exact**2)))
    assert errors['Bx'] == dict(mae=0., rms=0.)


@pytest.mark.parametrize(('key', 'value', 'message'), (
    ('time', 0.05, 't=0.1'),
    ('gamma', 5 / 3, 'gamma=2'),
    ('mu', 2., 'mu=1'),
    ('By', np.ones(128), 'plateaus'),
    ('p', np.zeros(128), 'positive'),
))
def test_brio_wu_reference_rejects_incompatible_inputs(tmp_path, key, value, message):
    data = referenceData()
    data[key] = value
    path = tmp_path / 'reference.npz'
    np.savez(path, **data)
    with pytest.raises(ValueError, match=message):
        loadReference(path)


def test_brio_wu_cleaning_flags():
    required = ('--export-root', 'fixture')
    assert parseArgs(required).sigma == 0.2
    assert parseArgs((*required, '--sigma', '0')).sigma == 0.
    assert parseArgs((*required, '--no-cleaning')).sigma is None



def writeAthenaTable(path, data, *, columns='i x1v rho press vel1 vel2 vel3 Bcc1 Bcc2 Bcc3', indices=None):
    x = data['x']
    index = np.arange(len(x)) + 2 if indices is None else indices
    zero = np.zeros_like(x)
    rows = np.column_stack((index, x, data['rho'], data['p'], data['vx'], data['vy'],
                            zero, data['Bx'], data['By'], zero))
    np.savetxt(path, rows, fmt=('%04d',) + ('%.16e',) * 9,
               header=f"Athena++ data at time={data['time']:.6e}  cycle=37  variables=prim\n{columns}")


def test_brio_wu_reads_athena_primitives(tmp_path):
    path = tmp_path / 'reference.tab'
    expected = referenceData()
    expected['vx'][63], expected['vy'][64] = 0.7, -0.3
    expected['By'][64] = -0.12
    writeAthenaTable(path, expected)
    actual = loadReference(path)
    assert set(actual) == {'x', 'rho', 'p', 'vx', 'vy', 'Bx', 'By'}
    for key, values in actual.items():
        np.testing.assert_array_equal(values, expected[key])


@pytest.mark.parametrize(('time', 'tableOptions', 'message'), (
    (0.05, {}, 't=0.1'),
    (END, {'columns': 'i x1v rho press vel1 mom2 vel3 Bcc1 Bcc2 Bcc3'}, 'schema'),
    (END, {'indices': np.tile(np.arange(64) + 2, 2)}, 'single Athena'),
))
def test_brio_wu_rejects_incompatible_athena_tables(tmp_path, time, tableOptions, message):
    path = tmp_path / 'reference.tab'
    data = referenceData()
    data['time'] = time
    writeAthenaTable(path, data, **tableOptions)
    with pytest.raises(ValueError, match=message):
        loadReference(path)


def test_brio_wu_video_requires_plotting(tmp_path):
    with pytest.raises(ValueError, match='Video requires plot=True'):
        runBrioWu(64, SPMHDConfig(gamma=2.), exportRoot=tmp_path, plot=False, video=True)
