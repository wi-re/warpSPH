"""Synthetic startup, replay, and independent-ensemble tests."""
from dataclasses import replace
import json

import numpy as np
import pytest

import nd21_2d_envelope as envelope
import nd21_2d_reference as reference
from nd21_2d_envelope import (
    CLOCKS, HISTORY, OBSERVED, PHYSICAL, REPLAY_RATES, REPLAY_STATE, VORTEX,
    assess, limits, periodicDifference, prepare, restoredSteps, score, verifyPerturbation,
)


def snapshots(times=VORTEX.times):
    axis = -.5 + (np.arange(8) + .5)/8
    x, y = np.meshgrid(axis, axis)
    shape = (len(times), x.size)
    data = {k: np.ones(shape, dtype=np.float64) for k in OBSERVED}
    data.update(time=times, step=np.arange(len(times)), kind=np.zeros(shape, dtype=int))
    data['x'][:] = x.ravel()
    data['y'][:] = y.ravel()
    data['p'][:] = reference.GAMMA-1.
    return data


def test_coarse_scores_use_late_window_and_position_uses_minimum_image():
    base = snapshots()
    changed = {k: v.copy() for k, v in base.items()}
    late = base['time'] >= .5
    changed['Bx'][~late] += .7
    changed['Bx'][late] += .1 + .2*(base['time'][late, None]-.5)
    raw = score(prepare(base), prepare(changed))
    assert raw['aggregate']['Bx'] == pytest.approx(dict(timeMean=.15, frameMax=.2))
    assert raw['series']['Bx'][0] == pytest.approx(.7)
    assert raw['finiteTimeGrowth']['positionRMS'][0]['logRate'] is None
    delta = periodicDifference(np.array([.49, -.49, .125+2**-50]), np.array([-.49, .49, .125]))
    np.testing.assert_allclose(delta, [-.02, .02, 2**-50], atol=1.e-16, rtol=0.)


def test_simultaneous_empirical_gate_is_inclusive_and_outward_does_not_calibrate():
    def member(scale):
        return dict(aggregate={k: dict(timeMean=scale, frameMax=2*scale) for k in PHYSICAL})
    calibration = [member(i) for i in range(1, 9)]
    bound = limits(calibration)
    assert assess(member(8), calibration, bound)['passed']
    assert not assess(member(9), calibration, bound)['passed']
    outside = member(7)
    outside['aggregate']['Bx']['frameMax'] = 16.01
    verdict = assess(outside, calibration, bound)
    assert not verdict['passed']
    assert verdict['metrics']['Bx']['frameMax']['calibrationAtOrBelow'] == 8
    assert bound['Bx']['frameMax'] == 16


def test_signed_one_ulp_provenance_and_finite_time_growth():
    base, changed = snapshots(), snapshots()
    directions = np.where(np.arange(base['x'].shape[1])[:, None] % 2 == np.array([0, 1]), 1, -1)
    for j, k in enumerate(('vx', 'vy')):
        changed[k][0] = np.nextafter(base[k][0], np.copysign(np.inf, directions[:, j]))
    changed['vx'][changed['time'] >= .5] += .125
    changed['vx'][-1] = base['vx'][-1] + .25
    original, run = prepare(base), prepare(changed)
    verifyPerturbation(original, run, directions)
    rows = score(original, run)['finiteTimeGrowth']['velocityLabelRMS']
    assert rows[0]['start'] > 0.
    assert rows[1]['logRate'] == pytest.approx(2*np.log(2))
    assert rows[2]['logRate'] == pytest.approx(np.log(rows[2]['end']/rows[2]['start']))
    with pytest.raises(ValueError, match='initial vx'):
        verifyPerturbation(original, run, -directions)
    run.initial['rho'][1] += .1
    with pytest.raises(ValueError, match='initial rho'):
        verifyPerturbation(original, run, directions)


@pytest.mark.parametrize('field,value', [('rho', 0.), ('h', np.inf), ('p', np.nan), ('x', .501)])
def test_invalid_public_states_are_rejected(field, value):
    data = snapshots()
    data[field][50, 0] = value
    with pytest.raises(ValueError, match=field):
        prepare(data)


def replayReport(referenceRoot, config, original):
    time = [0., *original.time]
    dt = [t-s for s, t in zip(time, time[1:])] + [0.]
    rows = []
    for i, t in enumerate(time):
        clocks = {k: dict(peak=0., expected=t if k == 'time' else dt[i]) for k in CLOCKS}
        rows.append(dict(step=i, sourceStep=i-1 if i else None, time=t, sourceTime=time[i-1] if i else None,
                         inputDt=dt[i-1] if i else None, clocks=clocks,
                         state={k: dict(scaled=0.) for k in REPLAY_STATE},
                         rates={k: dict(scaled=0.) for k in REPLAY_RATES}))
    return dict(case=VORTEX.name, reference=str(referenceRoot), config=config, particles=len(original.mass),
                referenceSteps=len(rows)-1, steps=len(rows)-1, graphLaunches=len(rows)-1,
                completed=True, failure=None, replays=rows)


def test_restored_transition_checks_include_every_row_and_the_numerical_gates(tmp_path):
    times = np.array([0., .5, 1.])
    original = replace(prepare(snapshots(times), times), step=np.array([0, 2, 3]))
    config = {'case': VORTEX.name}
    replay = replayReport(tmp_path, config, original)
    assert restoredSteps(replay, tmp_path, config, original)
    replay['replays'][2]['rates']['dbx']['scaled'] = envelope.TOLERANCE
    assert not restoredSteps(replay, tmp_path, config, original)
    replay['replays'][2]['rates']['dbx']['scaled'] = 0.
    replay['replays'][2]['sourceStep'] = 0
    assert not restoredSteps(replay, tmp_path, config, original)


def test_envelope_does_not_erase_a_failed_strict_result_or_bypass_replay(monkeypatch, tmp_path):
    original = prepare(snapshots())
    original = replace(original, step=np.r_[0, np.arange(2, len(original.time)+1)])
    referenceRoot, candidate, ensemble, holdout, replay = (
        tmp_path/name for name in ('ref', 'gpu', 'ensemble', 'outward', 'replay.json'))
    monkeypatch.setattr(envelope, 'RESTORED_STEPS', int(original.step[-1]))
    monkeypatch.setattr(envelope, 'PARTICLES', original.mass.size)
    def seeded(direction):
        initial = original.initial.copy()
        for j, k in enumerate(('vx', 'vy')):
            initial[k] = np.nextafter(initial[k], np.copysign(np.inf, direction[:, j]))
        return replace(original, initial=initial)
    runByPath = {referenceRoot/'release/dumps.npz': original, candidate/'dumps.npz': original,
                 holdout/'dumps.npz': seeded(np.ones((original.mass.size, 2), dtype=int))}
    runByPath.update({ensemble/f'seed{seed}'/'dumps.npz': seeded(reference.perturbationSigns(seed, original.mass.size))
                      for seed in envelope.SEEDS})
    monkeypatch.setattr(envelope, 'loadRun', runByPath.__getitem__)
    for seed in envelope.SEEDS:
        root = ensemble/f'seed{seed}'
        root.mkdir(parents=True)
        (root/'case.json').write_text(json.dumps(
            dict(reference.deckMetadata(VORTEX), seed=seed, perturbVelocity=True, generator='PCG64')))
    holdout.mkdir()
    (holdout/'case.json').write_text(json.dumps(dict(reference.deckMetadata(VORTEX), perturbVelocity=True)))
    candidate.mkdir()
    config = dict(case=VORTEX.name)
    (candidate/'case.json').write_text(json.dumps(
        dict(case=VORTEX.name, config=config, deck=reference.deckMetadata(VORTEX), cleanSigma=None)))
    (candidate/'comparison.json').write_text(json.dumps(
        dict(case=VORTEX.name, cleanSigma=None, startup={k: dict(scaled=0.) for k in HISTORY},
             gates=dict(startup=True, sameSteps=True, states=False, clocks=False))))
    payload = replayReport(referenceRoot, config, original)
    # Use the stored schedule for each output, with the zero-time bootstrap.
    replay.write_text(json.dumps(payload))
    report = envelope.evaluate(referenceRoot, candidate, ensemble, holdout, replay)
    assert report['passed']
    assert not report['strictTrajectory']['passed']
    payload['replays'][4]['clocks']['dt']['peak'] = envelope.CLOCK_TOLERANCE
    replay.write_text(json.dumps(payload))
    report = envelope.evaluate(referenceRoot, candidate, ensemble, holdout, replay)
    assert not report['passed']
    assert report['gates']['candidateEnvelope']
    assert not report['gates']['restoredSteps']
