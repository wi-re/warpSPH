import json

import numpy as np
import pytest

from tensile_metrics import commonOutputs, tensileMetrics


def _equilibrium(time=(0., 1.)):
    time = np.array(time)
    x, y = np.meshgrid((.25, 1.25, 2.25, 3.25), (.5, 1.5, 2.5, 3.5))
    shape = (len(time), x.size)
    ones = np.ones(shape)
    data = dict(time=time, x=ones*x.ravel(), y=ones*y.ravel(), rho=ones.copy(),
                m=ones.copy(), Bx=ones.copy(), u=.075*ones)
    data.update({key: np.zeros(shape) for key in ('vx', 'vy', 'vz', 'By', 'Bz', 'dvx', 'dvy', 'dvz')})
    return data


def test_periodic_pairs_and_collapse():
    data = _equilibrium((0., 1., 2.))
    data['x'][1, 0], data['x'][1, 3] = .05, 3.95
    data['x'][2] = data['y'][2] = 2.
    result = tensileMetrics(data, [[0., 0.], [4., 4.]], 1.)
    ordered, pairs, collapse = result['history']
    assert ordered['nnDistMedian'] == 1.
    assert ordered['pairedFraction'] == 0.
    assert pairs['nnDistMin'] == pytest.approx(.1)
    assert pairs['pairedFraction'] == 2/16
    assert pairs['crowdedFraction'] == 0.
    assert pairs['pairedBackgroundAlignmentCosSquared'] == pytest.approx(1.)
    assert collapse['pairedFraction'] == collapse['crowdedFraction'] == collapse['coincidentFraction'] == 1.
    assert collapse['neighbourCountMean'] == 15.
    assert collapse['pairedBackgroundAlignmentCosSquared'] is None
    assert result['firstObservedPaired'] == dict(previousOutputTime=0., firstOutputTime=1., fraction=2/16)
    assert result['firstObservedCrowded'] == dict(previousOutputTime=1., firstOutputTime=2., fraction=1.)
    json.dumps(result, allow_nan=False)


def test_seed_projection_and_accepted_interval_acceleration():
    data = _equilibrium()
    columns = np.tile(np.arange(4), 4)
    signs = (-1.)**columns
    # An overall translation crosses the periodic seam while the seeded mode grows.
    data['x'][1] = (data['x'][0]+1.+.01*signs)%4.
    data['vx'][1] = .01*signs
    data['dvx'][1] = -.02*signs
    first, last = tensileMetrics(data, [[0., 0.], [4., 4.]], 1., columns=columns)['history']
    assert first['backgroundParallelIntervalAccelerationRMS'] is None
    assert last['seedDisplacementChangeOverInitialPerturbation'] == pytest.approx(1.)
    assert last['seedVelocity'] == pytest.approx(.01)
    assert last['retainedSeedAcceleration'] == pytest.approx(-.02)
    assert last['backgroundParallelIntervalAccelerationRMS'] == pytest.approx(.01)
    assert last['retainedAcceleration']['backgroundParallelRMS'] == pytest.approx(.02)
    assert last['retainedAcceleration']['localFieldParallelResidualRMS'] == pytest.approx(.02)
    assert last['momentumChangeNorm'] == pytest.approx(0., abs=1.e-15)


def test_exact_wave_has_no_parallel_acceleration_or_wave_error():
    data = _equilibrium((0., .13))
    angle = np.pi/6.
    axis = np.array([np.cos(angle), np.sin(angle), 0.])
    perp = np.array([-np.sin(angle), np.cos(angle), 0.])
    z = np.array([0., 0., 1.])
    for i, t in enumerate(data['time']):
        phase = 2.*np.pi*(data['x'][i]*axis[0]+data['y'][i]*axis[1]+t)
        velocity = .1*(np.sin(phase)[:, None]*perp+np.cos(phase)[:, None]*z)
        rate = .2*np.pi*(np.cos(phase)[:, None]*perp-np.sin(phase)[:, None]*z)
        for j, (v, b, dv) in enumerate(zip(('vx', 'vy', 'vz'), ('Bx', 'By', 'Bz'),
                                           ('dvx', 'dvy', 'dvz'), strict=True)):
            data[v][i] = velocity[:, j]
            data[b][i] = axis[j]+velocity[:, j]
            data[dv][i] = rate[:, j]
    result = tensileMetrics(data, [[0., 0.], [4., 4.]], 1., wave=True)
    point = result['history'][-1]
    assert result['exactWaveAccelerationRMS'] == pytest.approx(.2*np.pi)
    assert point['wave']['field']['relativeRMS'] < 1.e-13
    assert point['wave']['velocity']['relativeRMS'] < 1.e-13
    assert point['retainedAcceleration']['backgroundParallelRMS'] < 1.e-13
    assert point['retainedAcceleration']['vectorResidualRMS'] < 1.e-13
    assert point['retainedAcceleration']['localFieldParallelResidualRMS'] < 1.e-13
    assert point['backgroundParallelIntervalAccelerationRMS'] < 1.e-13
    assert result['firstObservedPaired'] is None


def test_exact_common_outputs_preserve_original_snapshot_indices():
    a, b = _equilibrium((0., .1, .2, .3)), _equilibrium((0., .15, .2))
    a['step'], b['step'] = np.array([0, 5, 10, 15]), np.array([0, 21, 42])
    a, b = commonOutputs(a, b)
    assert np.array_equal(a['time'], b['time'])
    assert a['time'].tolist() == [0., .2]
    assert a['step'].tolist() == [0, 10]
    assert b['step'].tolist() == [0, 42]


def test_prefix_excludes_unused_final_dt_and_stops_on_clock_drift():
    from validate_nd21_2d import trajectoryPrefix
    ref = dict(time=np.array([0., 0., 1., 2.]), dt=np.array([0., 1., 1., 1.]),
               x=np.zeros((4, 2)), dvx=np.zeros((4, 2)))
    a = {k: v.copy() for k, v in ref.items()}
    a['dt'][-1] = 42.
    a['x'][1, 0] = 1.
    a['dvx'][2, 0] = 1.e-5
    p = trajectoryPrefix(a, ref, {'x': 1.}, ('x', 'dvx'))
    assert p['maxUsedDtError'] == 0. and p['firstTimeDrift'] is None
    assert p['firstExceedance']['states'] is None
    assert p['firstExceedance']['rates']['step'] == 2
    a['time'][2] += 1.e-6
    a['x'][3, 1] = .3
    p = trajectoryPrefix(a, ref, {'x': 1.}, ('x', 'dvx'))
    assert p['rows'] == 3 and p['firstTimeDrift'] == 2
    assert p['firstExceedance']['states'] is None


def test_wave_sensitivity_checks_the_control_and_rectangular_wrap():
    from nd21_2d_reference import UNSTABLE
    from tensile_metrics import waveSensitivity
    ref = _equilibrium(UNSTABLE.times)
    ref['x'] *= .25
    ref['y'] *= .5
    ref['p'] = ref['h'] = ref['alpha'] = ref['rho']
    test = {k: v.copy() for k, v in ref.items()}
    test['y'][1, 0] += UNSTABLE.bounds[1, 1]-.02
    control = {k: v.copy() for k, v in ref.items()}
    for key in ('vx', 'vy'):
        control[key][0] = np.nextafter(control[key][0], np.inf)
    data = waveSensitivity(ref, test, control, UNSTABLE)
    assert data['warpSPH']['maxDistanceOverPsep'][1] == pytest.approx(.02/UNSTABLE.psep)
    control['vz'][0, 0] += 1.e-15
    with pytest.raises(ValueError, match='vz'):
        waveSensitivity(ref, test, control, UNSTABLE)
