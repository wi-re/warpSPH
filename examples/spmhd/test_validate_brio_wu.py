"""Standalone checks for the saved Brio–Wu validation gates."""

import json
import math

import numpy as np
import pytest

from validate_brio_wu import MAE_LIMITS, main


def saved(root, name, nx=128, dt=0.00025, errors=1., **changes):
    path = root / name
    path.mkdir()
    row = dict(case='brio-wu', gamma=2., mu=1., nx=nx, time=0.1, steps=400,
               dtype='torch.float64', cleaningSigma=0.2, tensileCorrection=1.,
               alphaViscosity=1., alphaResistivity=1., seconds=6.,
               firstDt=dt, minDt=dt, maxDt=dt, dtMax=dt,
               minima=dict(rho=0.125, u=0.24, p=0.1), minGapOverDx=0.15,
               referencePath='reference.npz', referencePointCount=4096,
               quietPlateauErrors={side: dict.fromkeys(MAE_LIMITS, 0.) for side in ('left', 'right')},
               referenceErrors={key: {'mae': 0.0 if key == 'Bx' else limit * errors / 2}
                                for key, limit in MAE_LIMITS.items()},
               initial=dict(total=2., entropyProxy=1., momentum=[0., 0., 0.]),
               final=dict(total=2.002, entropyProxy=1.1, momentum=[0., 0., 0.]),
               checks={'particleOrder': True, 'longitudinalMotion': True})
    row.update(changes)
    (path / 'metrics.json').write_text(json.dumps(row))
    np.savez(path / 'profile.npz', time=0.1, x=[-0.4, 0., 0.4],
             vx=[0., 0.5, 0.], vy=[0., 0.4, 0.], Bx=[0.75, 0.75, 0.75])
    return path


def test_passes_matched_pair_and_coarse_half_timestep(tmp_path, capsys):
    coarse = saved(tmp_path, 'coarse')
    fine = saved(tmp_path, 'fine', nx=256, dt=0.000125, errors=0.8, resistivitySignal='fast', kernel='cubic')
    half = saved(tmp_path, 'half', dt=0.000125, resistivitySignal='fast')
    assert main([str(coarse), str(fine), '--half-dt', str(half)]) == 0
    output = capsys.readouterr().out
    assert 'Fine minus coarse MAE changes' in output
    assert 'Half timestep minus coarse MAE changes' in output
    assert 'ms/step' in output


@pytest.mark.parametrize('changes, message', [
    ({'minGapOverDx': -0.2}, 'FAIL  positive signed particle gap'),
    ({'minima': {'rho': 0.125, 'u': float('nan'), 'p': 0.1}}, 'FAIL  positive density'),
    ({'referencePath': 'another.npz'}, 'matching model settings, reference name and grid size'),
    ({'referencePointCount': 2048}, 'matching model settings, reference name and grid size'),
    ({'resistivitySignal': 'transverse'}, 'matching model settings, reference name and grid size'),
    ({'kernel': 'wendland2'}, 'matching model settings, reference name and grid size'),
])
def test_rejects_bad_refinement_evidence(tmp_path, capsys, changes, message):
    coarse = saved(tmp_path, 'coarse')
    fine = saved(tmp_path, 'fine', nx=256, errors=0.8, **changes)
    assert main([str(coarse), str(fine)]) == 1
    output = capsys.readouterr()
    assert message in output.out + output.err


def test_recomputes_motion_from_profile(tmp_path, capsys):
    coarse = saved(tmp_path, 'coarse')
    fine = saved(tmp_path, 'fine', nx=256, errors=0.8)
    np.savez(fine / 'profile.npz', time=0.1, x=[0.], vx=[0.], vy=[0.4], Bx=[0.75])
    assert main([str(coarse), str(fine)]) == 1
    assert 'FAIL  resolved longitudinal and transverse motion' in capsys.readouterr().out


@pytest.mark.parametrize('changes, message', [
    ({'dt': 0.0002}, 'FAIL  measured coarse initial timestep halved'),
    ({'alphaConductivity': 1.}, 'half-timestep run to match the coarse'),
    ({'alphaResistivity': 0.}, 'half-timestep run to match the coarse'),
    ({'resistivitySignal': 'transverse'}, 'half-timestep run to match the coarse'),
    ({'kernel': 'wendland2'}, 'half-timestep run to match the coarse'),
])
def test_verifies_half_timestep_and_settings(tmp_path, capsys, changes, message):
    coarse = saved(tmp_path, 'coarse')
    fine = saved(tmp_path, 'fine', nx=256, dt=0.000125, errors=0.8)
    half = saved(tmp_path, 'half', **{'dt': 0.000125, **changes})
    assert main([str(coarse), str(fine), '--half-dt', str(half)]) == 1
    output = capsys.readouterr()
    assert message in output.out + output.err



def test_saved_sqrt_support_requires_the_explicit_mode_and_successive_radii(tmp_path, capsys):
    seed = saved(tmp_path, 'seed', nx=256)
    middle = saved(tmp_path, 'middle', nx=512, supportDx=4 * math.sqrt(2), errors=0.8)
    fine = saved(tmp_path, 'fine', nx=1024, supportDx=8., errors=0.6)
    assert main([str(seed), str(middle)]) == 1
    assert 'use --sqrt-support' in capsys.readouterr().err
    assert main([str(seed), str(middle), '--sqrt-support']) == 0
    assert 't/R=9.05097' in capsys.readouterr().out
    assert main([str(middle), str(fine), '--sqrt-support']) == 0
    assert main([str(seed), str(fine), '--sqrt-support']) == 1
    assert 'successive doublings' in capsys.readouterr().err
    wrong = saved(tmp_path, 'wrong', nx=512, supportDx=8., errors=0.7)
    assert main([str(seed), str(wrong), '--sqrt-support']) == 1


def test_saved_half_timestep_requires_same_support(tmp_path, capsys):
    coarse = saved(tmp_path, 'coarse', nx=256)
    fine = saved(tmp_path, 'fine', nx=512, supportDx=4 * math.sqrt(2), errors=0.8)
    half = saved(tmp_path, 'half', nx=256, dt=0.000125, supportDx=4.1)
    assert main([str(coarse), str(fine), '--sqrt-support', '--half-dt', str(half)]) == 1
    assert 'model, support and reference' in capsys.readouterr().err
