"""Registered exposed geometry requires an active detector at case setup."""

import pytest

from warpSPH.cases import importCase
from warpSPH.runner import CaseSpec, resolvedConfiguration
from warpSPH.runner.runner import prepareContext


def prepare(name, *, scheme=None, params=None, **overrides):
    case = importCase(name)
    spec = CaseSpec(caseName=name, scheme=scheme or case.scheme, params=case.params)
    spec = spec.merged(**case.defaults).merged(device='cpu', params=params, **overrides)
    return prepareContext(case, spec)


@pytest.mark.parametrize('name', [
    'squarePatch', 'droplet', 'impact', 'staticBlob', 'hydrostaticColumn',
    'columnCollapse', 'dambreak', 'openFlow', 'sloshingTank',
])
def test_exposed_case_cannot_disable_detection(name):
    with pytest.raises(ValueError, match=rf'{name}: exposed liquid requires active free-surface detection'):
        prepare(name, params={'freeSurface': False})


@pytest.mark.parametrize('name', ['squarePatch', 'droplet', 'impact', 'dambreak', 'openFlow', 'sloshingTank'])
def test_default_exposed_case_configures_stage_detector(name):
    ctx = prepare(name)
    assert resolvedConfiguration(ctx)['surfaceDetection'] == {
        'required': True, 'enabled': True, 'status': 'stage-detector-configured',
    }


def test_legacy_disable_is_rejected_with_other_solver_overrides():
    with pytest.raises(ValueError, match='requires active free-surface detection'):
        prepare('squarePatch', params={'freeSurface': False},
                schemeOverrides={'pressureForceTerm': 'nonConservative'})


def test_blob_can_be_filled_but_still_exposed_on_a_nonperiodic_axis():
    with pytest.raises(ValueError, match='requires active free-surface detection'):
        prepare('staticBlob', periodic=[True, False],
                params={'blobHalfSize': 0.5, 'freeSurface': False})


@pytest.mark.parametrize('name,params', [
    ('tgv', {'freeSurface': False}),
    ('drivenSquare', {'freeSurface': False}),
    ('staticBlob', {'blobHalfSize': 0.5, 'freeSurface': False}),
    ('hydrostaticColumn', {'fillRatio': 1.0, 'freeSurface': False}),
    ('dambreak', {'fullyPeriodic': True, 'fluidWidth': 1.0, 'fillRatio': 1.0, 'freeSurface': False}),
    ('dambreak', {'fluidWidth': 1.0, 'fillRatio': 1.0, 'freeSurface': False}),
    ('sloshingTank', {'fillDepth': 0.508, 'freeSurface': False}),
])
def test_enclosed_or_filled_case_can_disable_detection(name, params):
    ctx = prepare(name, params=params)
    assert resolvedConfiguration(ctx)['surfaceDetection'] == {
        'required': False, 'enabled': False, 'status': 'disabled',
    }


@pytest.mark.parametrize('params', [
    {'fullyPeriodic': True, 'fluidWidth': 0.5, 'fillRatio': 1.0},
    {'fullyPeriodic': True, 'fluidWidth': 1.0, 'fillRatio': 0.5},
    {'semiPeriodic': True, 'fluidWidth': 0.5, 'fillRatio': 1.0},
])
def test_periodic_search_does_not_enclose_partly_filled_liquid(params):
    ctx = prepare('dambreak', params=params)
    assert resolvedConfiguration(ctx)['surfaceDetection'] == {
        'required': True, 'enabled': True, 'status': 'stage-detector-configured',
    }


@pytest.mark.parametrize('scheme', ['dfsph', 'dfsphPredictor', 'dfsphShift', 'iisph'])
def test_exposed_projection_reported_as_unqualified(scheme):
    with pytest.warns(RuntimeWarning, match=rf'{scheme}.*projection stage.*unqualified'):
        ctx = prepare('staticBlob', scheme=scheme)
    assert resolvedConfiguration(ctx)['surfaceDetection'] == {
        'required': True, 'enabled': True, 'status': 'projection-unqualified',
    }


@pytest.mark.parametrize('name', ['hydrostaticColumn', 'columnCollapse'])
def test_column_defaults_keep_the_projection_diagnostic(name):
    with pytest.warns(RuntimeWarning, match=rf'{name}: dfsph.*projection stage.*unqualified'):
        ctx = prepare(name)
    assert resolvedConfiguration(ctx)['surfaceDetection'] == {
        'required': True, 'enabled': True, 'status': 'projection-unqualified',
    }


def test_exposed_no_shift_ac_still_requires_detector():
    ctx = prepare('impact', scheme='artificialCompressible')
    assert not ctx.schemeConfig.shiftProperties.active
    assert resolvedConfiguration(ctx)['surfaceDetection'] == {
        'required': True, 'enabled': True, 'status': 'stage-detector-configured',
    }
    with pytest.raises(ValueError, match='requires active free-surface detection'):
        prepare('impact', scheme='artificialCompressible', params={'freeSurface': False})
