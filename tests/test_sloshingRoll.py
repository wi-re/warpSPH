"""Gravity in the rolling tank frame follows the configured motion table."""

import lzma
import math
from types import SimpleNamespace

import pytest
import torch

from warpSPH.cases import importCase
from warpSPH.runner import CaseSpec, prepareContext


def prepare(**params):
    case = importCase('sloshingTank')
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=case.params)
    return prepareContext(case, spec.merged(**case.defaults).merged(device='cpu', params=params))


def checkGravity(ctx, t, angleDeg):
    clock = torch.tensor(t, dtype=ctx.dtype, device=ctx.device)
    ctx.case.postStep(ctx, SimpleNamespace(t=clock), 0)
    angle = math.radians(angleDeg)
    expected = clock.new_tensor([-math.sin(angle), -math.cos(angle)])
    torch.testing.assert_close(ctx.schemeConfig.gravityConfig.direction, expected, rtol=1e-6, atol=1e-7)


def test_installed_roll_uses_smoothed_angles(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    ctx = prepare()
    # Samples at 1.23450 and 1.23455 s in the original SPHERIC lateral water table.
    checkGravity(ctx, 1.23450, -3.2796704)
    checkGravity(ctx, 1.234525, (-3.2796704 - 3.2801312) / 2)


@pytest.mark.parametrize('layout', ['motion', 'legacy', 'legacyWithExtraColumn'])
def test_roll_override_and_clock_offset(layout, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    if layout == 'motion':
        path = tmp_path / 'roll.tsv.xz'
        with lzma.open(path, 'wt') as table:
            table.write('time_s\tangle_deg\n1\t10\n2\t30\n4\t-10\n')
    else:
        path = tmp_path / 'roll.txt'
        rows = [
            'Time[s]\tPressure[mbar]\tPosition_smooth_splines[deg]\tVelocity[deg/s]\tAcceleration[deg/s2]\tPosition_original[deg]',
            '1\t100\t10\t0\t0\t-100',
            '2\t200\t30\t0\t0\t-200',
            '4\t300\t-10\t0\t0\t-300',
        ]
        if layout == 'legacyWithExtraColumn':
            rows = [row + '\textra' for row in rows]
        path.write_text('\n'.join(rows) + '\n')
    ctx = prepare(rollDataFile=path.name, rollStartTime=1.25)
    checkGravity(ctx, -0.5, 10)
    checkGravity(ctx, 0.25, 20)
    checkGravity(ctx, 1.75, 10)
    checkGravity(ctx, 4.0, -10)


@pytest.mark.parametrize('rows', ['0\t0\n', '0\t0\n0\t1\n', '0\t0\n1\tinf\n'])
def test_invalid_roll_is_rejected_at_setup(rows, tmp_path):
    path = tmp_path / 'roll.tsv'
    path.write_text('time_s\tangle_deg\n' + rows)
    with pytest.raises(ValueError, match='finite samples at strictly increasing times'):
        prepare(rollDataFile=str(path))
