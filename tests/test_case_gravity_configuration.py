from types import SimpleNamespace

import pytest
import torch

from warpSPH.cases.freeSurface.columnCollapse import columnCollapseCase
from warpSPH.cases.freeSurface.oscillatingDroplet import oscillatingDropletCase
from warpSPH.cases.periodic.randomFlow import randomFlowCase
from warpSPH.modules.gravity.wrapper import computeGravity
from warpSPH.runner import CaseSpec, prepareContext


def _context(case, scheme, *, dim=2, **params):
    spec = CaseSpec(**case.defaults).merged(device='cpu', scheme=scheme, dim=dim,
                                          params=dict(case.params, **params))
    return prepareContext(case, spec)


def _acceleration(ctx, xy=(0., 0.)):
    positions = torch.tensor([xy], dtype=ctx.dtype, device=ctx.device)
    state = SimpleNamespace(positions=positions, velocities=torch.zeros_like(positions))
    return computeGravity(state, ctx.config, ctx.schemeConfig, None)[0]


@pytest.mark.parametrize(('angle', 'expected'), [
    (0., [0., -9.81]),
    (30., [4.905, -8.495709]),
    (-30., [-4.905, -8.495709]),
])
def test_column_tilt_reaches_directional_force(angle, expected):
    ctx = _context(columnCollapseCase, 'deltaSPH', tiltDeg=angle)
    torch.testing.assert_close(_acceleration(ctx), torch.tensor(expected, dtype=ctx.dtype))


def test_column_tilt_rotates_the_requested_direction():
    ctx = _context(columnCollapseCase, 'deltaSPH', tiltDeg=30., gravityDirection=[1., 0.])
    expected = [8.495709, 4.905]
    torch.testing.assert_close(_acceleration(ctx), torch.tensor(expected, dtype=ctx.dtype))


@pytest.mark.parametrize(('dim', 'params', 'message'), [
    (3, {}, 'two-dimensional tank'),
    (2, {'tiltDeg': float('inf')}, 'tiltDeg must be finite'),
    (2, {'tiltDeg': 'invalid'}, 'tiltDeg must be finite'),
    (2, {'gravityDirection': [1.]}, '2 finite components'),
    (2, {'gravityDirection': [float('nan'), 1.]}, '2 finite components'),
    (2, {'gravityDirection': [0., 0.]}, 'nonzero for directional gravity'),
])
def test_column_rejects_invalid_gravity_inputs(dim, params, message):
    with pytest.raises(ValueError, match=message):
        _context(columnCollapseCase, 'deltaSPH', dim=dim, **params)


@pytest.mark.parametrize('scheme', ['deltaSPH', 'artificialCompressible'])
@pytest.mark.parametrize(('gravity_type', 'vector', 'expected'), [
    ('Directional', [0., 1.], [0., 2.]),
    ('PointSource', [0.25, -0.25], [2., 0.]),
    ('PotentialField', [0.25, -0.25], [1., 0.]),
])
def test_shared_configuration_routes_direction_or_origin(scheme, gravity_type, vector, expected):
    ctx = _context(oscillatingDropletCase, scheme, gravityType=gravity_type,
                   gravityDirection=vector, gravityMagnitude=2.)
    torch.testing.assert_close(_acceleration(ctx, (0., -0.25)), torch.tensor(expected, dtype=ctx.dtype))


@pytest.mark.parametrize(('dim', 'gravity_type', 'position', 'expected'), [
    (1, 'Directional', (0.,), [-2.]),
    (3, 'Directional', (0., 0., 0.), [0., -2., 0.]),
    (3, 'PotentialField', (0.25, -0.25, 0.), [-1., 1., 0.]),
])
def test_shared_gravity_defaults_match_the_case_dimension(dim, gravity_type, position, expected):
    ctx = _context(randomFlowCase, 'deltaSPH', dim=dim, gravity=True,
                   gravityType=gravity_type, gravityMagnitude=2.)
    torch.testing.assert_close(_acceleration(ctx, position), torch.tensor(expected, dtype=ctx.dtype))
