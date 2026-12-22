"""Static checks for the Brio–Wu initializer and the spatial comparison."""
from dataclasses import asdict, replace
import json
import math

import numpy as np
import pytest
import torch

from brio_wu import END, ParticleOrder, loadReference, parseArgs, positiveState, profileErrors, runBrioWu
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.spmhd import refreshDensity
from warpSPH.sample.brioWuSPMHD import BRIO_WU_KERNELS, brioWuSPMHD


@pytest.mark.parametrize(('kernel', 'massFactor'), [('cubic', 1.), ('wendland2', 1024 / 1025)])
def test_brio_wu_starts_from_summed_density(kernel, massFactor):
    nx = 64
    model = SPMHDConfig(gamma=2.)
    system, config, _ = brioWuSPMHD(nx, model=model, kernel=BRIO_WU_KERNELS[kernel])
    state = system.state
    x = state.positions[:, 0]
    assert system.adjacency is not None and system.t == 0
    torch.testing.assert_close(x, (torch.arange(2 * nx).to(x) + 0.5) / nx - 1)
    torch.testing.assert_close(state.supports, x.new_full(x.shape, 4 * config.dx))
    assert config.kernel == BRIO_WU_KERNELS[kernel] and not config.calibrateNormalization
    torch.testing.assert_close(state.masses[:nx], x.new_full((nx,), config.dx * massFactor))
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


def test_brio_wu_cleaning_and_kernel_flags():
    required = ('--export-root', 'fixture')
    assert parseArgs(required).sigma == 0.2
    assert parseArgs((*required, '--sigma', '0')).sigma == 0.
    assert parseArgs((*required, '--no-cleaning')).sigma is None
    assert parseArgs(required).kernel == 'cubic'
    assert parseArgs((*required, '--kernel', 'wendland2')).kernel == 'wendland2'
    assert parseArgs(required).support_dx == 4.
    assert parseArgs((*required, '--support-dx', '5.656854249492381')).support_dx == 4 * math.sqrt(2)
    assert not parseArgs(required).save_crossing
    assert parseArgs((*required, '--save-crossing')).save_crossing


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


@pytest.mark.parametrize(('pair', 'location', 'midpoint'), (
    ((63, 64), 'center', 0.),
    ((127, 0), 'periodicSeam', -1.),
))
def test_brio_wu_records_first_crossing_and_later_minimum(pair, location, midpoint):
    model = SPMHDConfig(gamma=2.)
    system, config, _ = brioWuSPMHD(64, model=model)
    state = system.state
    pressure, _ = positiveState(state, model, 0.)
    probe = ParticleOrder(state, pressure, config.dx, 0.)
    first, following = pair
    before = state.positions[:, 0].clone()

    # A particle moving through the seam must still have positive cyclic
    # neighbor gaps. This state is manually constructed without solver steps.
    state.positions[:, 0] = (before + 0.01 + 1) % 2 - 1
    probe.observe(state, pressure, 1, 0.01)
    assert probe.firstOrderViolation is None

    state.positions[:, 0] = before
    delta = config.dx / 4
    state.positions[first, 0] = midpoint + delta
    state.positions[following, 0] = midpoint - delta
    state.velocities[first, 1] = 0.25
    state.densities[following] = 0.4
    pressure[following] = 0.2
    state.fieldOverDensity[following, 1] = 0.5
    probe.observe(state, pressure, 2, 0.02)

    event = probe.firstOrderViolation
    assert event['step'] == 2 and event['time'] == 0.02
    assert event['pairUIDs'] == list(pair) and event['sameStepPairUIDs'] == [list(pair)]
    assert event['gapOverDx'] == pytest.approx(-0.5)
    assert event['initialTransition'] == location and event['spansInitialMassJump']
    assert event['x'] == pytest.approx(midpoint)
    assert event['xFromCentralJump'] == pytest.approx(midpoint)
    assert event['xFromSeamJump'] == pytest.approx(-1. if midpoint == 0 else 0.)
    assert [row['uid'] for row in event['neighborhood']] == [(first + k) % 128 for k in (-1, 0, 1, 2)]
    a, b = event['neighborhood'][1:3]
    assert a['velocity'] == [0., 0.25, 0.]
    assert a['initialMass'] == pytest.approx(float(state.masses[first]))
    assert b['initialMass'] == pytest.approx(float(state.masses[following]))
    assert (b['rho'], b['p'], b['By']) == pytest.approx((0.4, 0.2, 0.2))
    prior = event['previousAccepted']
    assert prior['step'] == 1 and prior['time'] == 0.01
    assert prior['pairUIDs'] == list(pair) and prior['gapOverDx'] == pytest.approx(1., abs=2e-5)
    assert prior['neighborhood'][1]['velocity'] == [0., 0., 0.]
    assert prior['neighborhood'][2]['p'] != b['p']

    state.positions[first, 0] += delta
    state.positions[following, 0] -= delta
    probe.observe(state, pressure, 3, 0.03)
    metrics = probe.metrics()
    assert metrics['minGapOverDx'] == pytest.approx(-1.)
    assert metrics['minimumGap']['step'] == 3 and metrics['minimumGap']['pairUIDs'] == list(pair)
    assert metrics['firstOrderViolation'] == event



@pytest.mark.parametrize(('nx', 'supportDx'), [(512, 4 * math.sqrt(2)), (1024, 8.)])
def test_sqrt_support_uses_measured_density_and_calibrated_cubic_mass(nx, supportDx):
    model = SPMHDConfig(gamma=2.)
    system, config, _ = brioWuSPMHD(nx, model=model, supportDx=supportDx)
    state = system.state
    x = state.positions[:, 0]
    assert config.n_h == supportDx
    torch.testing.assert_close(state.supports, x.new_full(x.shape, supportDx / nx))

    # Independent 1D cubic sum on a uniform, unit-density calibration lattice.
    q = np.abs(np.arange(-math.ceil(supportDx), math.ceil(supportDx) + 1)) / supportDx
    normalizedSum = (8 / (3 * supportDx)) * np.sum(np.maximum(1 - q, 0.)**3
                                                  - 4 * np.maximum(0.5 - q, 0.)**3)
    torch.testing.assert_close(state.masses[:nx], x.new_full((nx,), config.dx / normalizedSum))
    torch.testing.assert_close(state.masses[:nx], 8 * state.masses[nx:])

    plateau = (x.abs() > state.supports) & (1 - x.abs() > state.supports)
    densityTarget = torch.where(x < 0, 1., 0.125).to(x)
    torch.testing.assert_close(state.densities[plateau], densityTarget[plateau])
    assert torch.any((state.densities - densityTarget).abs() > 0.01)
    p, _ = positiveState(state, model, system.t)
    torch.testing.assert_close(p, torch.where(x < 0, 1., 0.1).to(x))
    field = state.magneticField
    torch.testing.assert_close(field[:, 0], x.new_full(x.shape, 0.75))
    torch.testing.assert_close(field[:, 1], torch.where(x < 0, 1., -1.).to(x))


def test_brio_wu_tracks_first_light_pairs_through_endpoint():
    nx = 64
    system, config, _ = brioWuSPMHD(nx, model=SPMHDConfig(gamma=2.))
    state = system.state
    probe = ParticleOrder(state, state.densities, config.dx, 0.)
    for step, fraction, speed in ((1, 0.25, -0.5), (2, 0.5, 0.125)):
        state.positions[nx + 1, 0] = state.positions[nx, 0] + fraction * config.dx
        state.positions[-2, 0] = 1 - state.positions[nx + 1, 0]
        state.velocities[nx + 1, 0] = speed
        state.velocities[-2, 0] = -speed
        probe.observe(state, state.densities, step, 0.05 * step)

    events = probe.metrics()['firstLightPairs']
    assert events['center']['pairUIDs'] == [64, 65]
    assert events['periodicSeam']['pairUIDs'] == [126, 127]
    for pair in events.values():
        assert pair['endpoint']['time'] == pytest.approx(0.1)
        assert pair['endpoint']['gapOverDx'] == pytest.approx(0.5)
        assert pair['endpoint']['relativeVx'] == pytest.approx(0.125)
        assert pair['minimumGap']['time'] == pytest.approx(0.05)
        assert pair['minimumGap']['gapOverDx'] == pytest.approx(0.25)
        assert pair['minimumGap']['relativeVx'] == pytest.approx(-0.5)



@pytest.mark.parametrize('kernel', ['cubic', 'wendland2'])
def test_saved_pre_crossing_forces_close_against_core(kernel, tmp_path):
    from brio_wu_crossing import auditCrossing

    nx = 64
    model = SPMHDConfig(gamma=2., tensileCorrection=0.5, alphaViscosity=1.)
    system, config, _ = brioWuSPMHD(nx, model=model, kernel=BRIO_WU_KERNELS[kernel])
    state = system.state
    b = state.magneticField
    b[:, 0] += 0.05 * state.positions[:, 0].sin()
    state.positions[nx + 1, 0] = state.positions[nx, 0] + 1e-6
    state.positions[-2, 0] = 1 - state.positions[nx + 1, 0]
    state.velocities[nx, 0] = 0.3
    state.velocities[-1, 0] = -0.3
    refreshDensity(system, config)
    state.fieldOverDensity = b / state.densities[:, None]
    pressure, _ = positiveState(state, model, 0.025)
    path = tmp_path / 'crossing.npz'
    probe = ParticleOrder(state, pressure, config.dx, 0.025, crossingPath=path,
                          crossingMetadata=dict(nx=nx, kernel=kernel, supportDx=config.n_h,
                                                verletScale=config.verletScale, model=json.dumps(asdict(model))))
    assert not path.exists()
    moved = replace(state, positions=state.positions.clone(), internalEnergies=2 * state.internalEnergies,
                    fieldOverDensity=2 * state.fieldOverDensity)
    moved.positions[nx + 1, 0] = moved.positions[nx, 0] - 1e-6
    moved.positions[-2, 0] = 1 - moved.positions[nx + 1, 0]
    probe.observe(moved, 2 * pressure, 1, 0.0251)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['positions'], state.positions.numpy())
        np.testing.assert_array_equal(saved['field'], state.magneticField.numpy())
        np.testing.assert_array_equal(saved['pressure'], pressure.numpy())
    report = auditCrossing(path)
    assert report['closed'] and report['time'] == 0.025 and report['crossingTime'] == 0.0251
    assert report['primaryPairUIDs'] == [64, 65]
    assert {tuple(row['pairUIDs']) for row in report['pairs']} == {(64, 65), (126, 127)}
    for pair in report['pairs']:
        assert pair['signedGap'] > 0 and pair['relativeVelocityX'] < 0
        assert len(pair['neighbors']) >= 6
        assert abs(pair['relativeAccelerationX']['viscosity']) > 0
        assert set(pair['closure']) == {'gasPressure', 'magneticPressure', 'tension', 'xi',
                                        'viscosity', 'stageFromCorePieces', 'stageFromPairSums'}
