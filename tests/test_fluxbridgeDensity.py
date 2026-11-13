"""Lean wall-density port, with matched Scene and independent AD controls.

Repeated tiny simulation/restart controls intentionally omit video.
"""
from copy import copy
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip('warpSPHBoundaries')
from warpSPHBoundaries.scene import AnalyticBoundary, Body, BoxRep
from warpSPHCore import KernelFunctions, ParticleState
from warpSPHCore._backend import BACKEND
from warpSPHCore.type_config import get_torch_precision
from warpSPH.boundary import buildBoundaryProvider
from warpSPH.configurations.region import RegionType
from warpSPH.modules.analyticBoundary.density import computeWallDensity
from warpSPH.modules.analyticBoundary import fluxbridgeDensity as module
from warpSPH.native import backend

pytestmark = pytest.mark.skipif(BACKEND != 'native' or backend() != 'native', reason='native stack')
DTYPE = get_torch_precision()
DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')
TOL = 3e-5 if DTYPE == torch.float32 else 2e-9


def fixture(solid='outside', kernel=KernelFunctions.Wendland2):
    body = Body(reps=[BoxRep((-.5, -.4), (.5, .4), solid=solid, dtype=DTYPE)], dtype=DTYPE)
    provider = buildBoundaryProvider([NS(type=RegionType.Boundary, representation=body)], DEVICE)
    x = torch.tensor([[.4, .08], [-.39, .1], [.36, .31], [0., 0.], [.8, .8]], device=DEVICE, dtype=DTYPE)
    h = x.new_full((len(x),), .35)
    state = ParticleState(positions=x, supports=h, masses=torch.ones_like(h), densities=torch.ones_like(h),
                          kinds=torch.zeros(len(h), device=DEVICE, dtype=torch.int32))
    rb = NS(representation=body, dynamic=False, centerOfMass=x.new_tensor([.01, -.02]),
            orientation=x.new_tensor(.13), linearVelocity=x.new_zeros(2), angularVelocity=x.new_zeros(()))
    provider.rigidBodies = [rb]
    scheme = NS(boundaryProvider=provider, rigidBodies=[rb], analyticWallMass=.73)
    return state, NS(kernel=kernel), scheme


def density(state, config, scheme):
    return computeWallDensity(state, config, scheme, massDensity=3.7, support=.35)


def legacy(scheme):
    old = AnalyticBoundary(scheme.boundaryProvider.scene, box_mode='polygon')
    old.rigidBodies = scheme.rigidBodies
    result = copy(scheme)
    result.boundaryProvider = old
    return result


@pytest.mark.parametrize('solid', ['inside', 'outside'])
@pytest.mark.parametrize('kernel', [KernelFunctions.Wendland2, KernelFunctions.Wendland4])
def test_physical_density_parity_and_workspace_reuse(solid, kernel, monkeypatch):
    state, config, scheme = fixture(solid, kernel)
    old = legacy(scheme)
    expected = density(state, config, old)
    actual = density(state, config, scheme)
    torch.testing.assert_close(actual, expected, atol=TOL, rtol=TOL)
    workspace = scheme.boundaryProvider._fluxbridgeDensity.step
    assert workspace.evaluator.backend == 'native' and workspace.pair_capacity == 4 * len(state.positions)
    snapshot = actual.clone()
    def forbidden(*args, **kwargs):raise AssertionError('selected density called Scene aggregate')
    monkeypatch.setattr(scheme.boundaryProvider, 'aggregate', forbidden)
    for scale in (1., 1.7):
        state.positions.add_(.003)
        scheme.analyticWallMass = .73 * scale
        old.analyticWallMass = scheme.analyticWallMass
        torch.testing.assert_close(density(state, config, scheme), density(state, config, old), atol=TOL, rtol=TOL)
        assert scheme.boundaryProvider._fluxbridgeDensity.step is workspace
        torch.testing.assert_close(actual, snapshot, atol=0, rtol=0)
        rb = scheme.rigidBodies[0]
        rb.linearVelocity, rb.angularVelocity = rb.linearVelocity.clone(), rb.angularVelocity.clone()
        density(state, config, scheme)
        assert scheme.boundaryProvider._fluxbridgeDensity.step is workspace
    rep = scheme.rigidBodies[0].representation.reps[0]
    rep.hi.add_(.02)
    torch.testing.assert_close(density(state, config, scheme), density(state, config, old), atol=TOL, rtol=TOL)
    assert scheme.boundaryProvider._fluxbridgeDensity.step is not workspace


def test_motion_eligibility_changes_retain_geometry_workspace():
    state, config, scheme = fixture()
    density(state, config, scheme)
    provider = scheme.boundaryProvider
    step = provider._fluxbridgeDensity.step
    rb = scheme.rigidBodies[0]
    rb.linearVelocity = rb.linearVelocity + .1
    assert module.densityIntegral(provider, state, config.kernel, .35) is None
    assert provider._fluxbridgeDensity.step is step
    assert module.densityIntegral(provider, state, config.kernel, .35) is None
    rb.linearVelocity = torch.zeros_like(rb.linearVelocity)
    density(state, config, scheme)
    assert provider._fluxbridgeDensity.step is step


@pytest.mark.parametrize('solid', ['inside', 'outside'])
def test_query_support_pose_products_and_interleaved_ownership(solid):
    state, config, scheme = fixture(solid)
    x, h = state.positions.clone(), state.supports.clone()
    rb = scheme.rigidBodies[0]
    center, angle = rb.centerOfMass.clone(), rb.orientation.clone()
    direction = x.new_tensor([.03, -.02, .01, .02, -.01, .03])
    pattern = torch.sin(torch.arange(len(h), device=DEVICE, dtype=DTYPE) + .3)
    def execute(control, sc):
        state.positions = x + control[:2]
        state.supports = h * (1 + control[2] * pattern)
        rb.centerOfMass = center + control[3:5]
        rb.orientation = angle + control[5]
        return density(state, config, sc)
    control = x.new_zeros(6, requires_grad=True)
    value = execute(control, scheme)
    saved = value.detach().clone()
    execute(control.detach() + .01 * direction, scheme)  # Overwrite reusable workspace.
    torch.testing.assert_close(value, saved, atol=0, rtol=0)
    load = pattern
    reverse = torch.autograd.grad(value, control, load)[0]
    old = legacy(scheme)
    expected = execute(control, old)
    old_reverse = torch.autograd.grad(expected, control, load)[0]
    torch.testing.assert_close(value, expected, atol=TOL, rtol=TOL)
    torch.testing.assert_close(reverse, old_reverse, atol=TOL, rtol=TOL)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(control, direction)
        primal, tangent = torch.autograd.forward_ad.unpack_dual(execute(dual, scheme))
    torch.testing.assert_close(primal, value, atol=0, rtol=0)
    torch.testing.assert_close((reverse * direction).sum(), (load * tangent).sum(), atol=TOL, rtol=TOL)
    if DTYPE == torch.float64:
        with torch.no_grad():
            difference = (execute(control + 1e-5 * direction, scheme) - execute(control - 1e-5 * direction, scheme)) / 2e-5
        torch.testing.assert_close(tangent, difference, atol=2e-8, rtol=2e-7)
    with pytest.raises(NotImplementedError, match='first-order'):
        torch.autograd.grad(execute(control, scheme).sum(), control, create_graph=True)


def test_status_budget_guards_and_recovery(monkeypatch):
    state, config, scheme = fixture()
    density(state, config, scheme)
    original = state.supports.clone()
    state.supports[0] = -1
    with pytest.raises(ValueError, match='positive supports'):
        density(state, config, scheme)
    state.supports = original
    state.positions[0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite positions'):
        density(state, config, scheme)
    state.positions[0, 0] = .4
    expected = density(state, config, legacy(scheme))
    torch.testing.assert_close(density(state, config, scheme), expected, atol=TOL, rtol=TOL)
    monkeypatch.setattr(module, 'MAX_BYTES', 1)
    with pytest.raises(ValueError, match='budget'):
        density(state, config, scheme)


def test_failed_preparation_never_changes_route_on_retry(monkeypatch):
    state, config, scheme = fixture()
    rep = scheme.boundaryProvider.bodies[0].reps[0]
    rep.hi.copy_(rep.lo - 1)
    def forbidden(*args, **kwargs):raise AssertionError('failed preparation silently used Scene')
    monkeypatch.setattr(scheme.boundaryProvider, 'aggregate', forbidden)
    for _ in range(2):
        with pytest.raises(ValueError, match='rectangle bounds'):
            density(state, config, scheme)


@pytest.mark.parametrize('scope', ['support', 'moving', 'dynamic', 'shape_ad', 'table', 'legacy', 'periodic', 'surface', 'mixed'])
def test_unported_scopes_keep_scene_route(scope, monkeypatch):
    state, config, scheme = fixture()
    provider = scheme.boundaryProvider
    if scope == 'moving':scheme.rigidBodies[0].linearVelocity[0] = .1
    if scope == 'dynamic':scheme.rigidBodies[0].dynamic = True
    if scope == 'shape_ad':provider.bodies[0].reps[0].hi.requires_grad_()
    if scope == 'table':provider.box_mode = 'table'
    if scope == 'legacy':provider = scheme.boundaryProvider = legacy(scheme).boundaryProvider
    if scope == 'periodic':provider.bodies[0].periodic = object()
    if scope == 'surface':provider.bodies[0].reps = [provider.bodies[0].reps[0].surface()]
    if scope == 'mixed':monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'warp')
    class ReachedScene(Exception):pass
    def observed(*args, **kwargs):raise ReachedScene
    monkeypatch.setattr(provider, 'aggregate', observed)
    with pytest.raises(ReachedScene):
        computeWallDensity(state, config, scheme, support=None if scope == 'support' else .35)


def test_structural_provider_does_not_acquire_optional_dependency(monkeypatch):
    import builtins
    state, config, scheme = fixture()
    raw = state.masses.new_full((1, len(state.masses)), .2)
    scheme.boundaryProvider = NS(rigidBodies=[], aggregate=lambda *args, **kwargs: NS(out={'lam': raw}))
    original = builtins.__import__
    def checked(name, *args, **kwargs):
        if name.startswith('warpSPHBoundaries'):raise AssertionError('custom provider imported optional boundary library')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', checked)
    torch.testing.assert_close(density(state, config, scheme), 3.7 * (.73 * raw.sum(0)), atol=0, rtol=0)


def test_empty_and_sampled_outputs():
    state, config, scheme = fixture()
    sampled = computeWallDensity(state, config, scheme, representation='particles', support=.35)
    assert not sampled.any() and not hasattr(scheme.boundaryProvider, '_fluxbridgeDensity')
    state.positions = state.positions[:0]
    for name in ('supports', 'masses', 'densities', 'kinds'):setattr(state, name, getattr(state, name)[:0])
    assert density(state, config, scheme).shape == (0,)


def test_saved_geometry_versions_and_query_count_rebuild():
    state, config, scheme = fixture()
    state.positions.requires_grad_()
    value = density(state, config, scheme)
    workspace = scheme.boundaryProvider._fluxbridgeDensity.step
    with torch.no_grad():scheme.boundaryProvider.bodies[0].reps[0].hi.add_(.01)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        torch.autograd.grad(value.sum(), state.positions)
    state.positions = state.positions.detach()[:2].clone()
    for name in ('supports', 'masses', 'densities', 'kinds'):setattr(state, name, getattr(state, name)[:2].clone())
    density(state, config, scheme)
    assert scheme.boundaryProvider._fluxbridgeDensity.step is not workspace
    assert scheme.boundaryProvider._fluxbridgeDensity.step.query_count == 2


@pytest.mark.skipif(not DEVICE.startswith('cuda'), reason='CUDA capture compatibility')
def test_capture_compatibility_retains_scene_route(capture_without_device_gc, monkeypatch):
    state, config, scheme = fixture()
    modern = density(state, config, scheme)
    old = legacy(scheme)
    expected = density(state, config, old)
    torch.testing.assert_close(modern, expected, atol=TOL, rtol=TOL)
    # Warm the retained Scene layout/geometry path before its selected capture.
    with monkeypatch.context() as patch:
        patch.setattr(module, 'densityIntegral', lambda *args, **kwargs: None)
        density(state, config, scheme)
    step = scheme.boundaryProvider._fluxbridgeDensity.step
    def forbidden(*args, **kwargs):raise AssertionError('capture entered unchecked polygon workspace')
    monkeypatch.setattr(step, 'update', forbidden)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):result = density(state, config, scheme)
    state.positions.add_(.01)
    graph.replay()
    torch.testing.assert_close(result, density(state, config, old), atol=0, rtol=0)


@pytest.mark.parametrize('scheme_name', ['iisph', 'dfsph'])
def test_matched_short_simulation_and_restart(tmp_path, scheme_name, monkeypatch):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPH.runner import run
    opts = dict(scheme=scheme_name, device=DEVICE, nx=8, dt=1e-4, maxDt=1e-4, adaptiveDt=False,
        neighborBackend='native', execution='eager', cudaGraph=False, particleOrder='morton',
        plot=False, video=False, quiet=True, progress=True, show=False, pipelineOutputs=False,
        store=True, storeMode='states', storeInterval=1, params=dict(wallRepresentation='analytic'))
    original = module.densityIntegral
    observed = []
    workspaces = []
    def modern(*args, **kwargs):
        result = original(*args, **kwargs)
        if result is not None:
            observed.append(1)
            workspaces.append(args[0]._fluxbridgeDensity.step)
        return result
    monkeypatch.setattr(module, 'densityIntegral', modern)
    full = run(dambreakCase, **opts, nSteps=4, exportRoot=str(tmp_path/'modern'))
    assert observed
    assert all(step is workspaces[-1] for step in workspaces[-4:])
    from warpSPH.evaluation.nativeLayout import config_view
    provider = full.ctx.schemeConfig.boundaryProvider
    workspace = provider._fluxbridgeDensity
    _, copied = config_view(full.ctx.config, full.ctx.schemeConfig, full.state.state)
    assert not hasattr(copied.boundaryProvider, '_fluxbridgeDensity')
    assert provider._fluxbridgeDensity is workspace
    checkpoint = Path(full.exportPath)/'trajectory/state_0001.h5'
    resumed = run(dambreakCase, **opts, nSteps=2, resumeFrom=str(checkpoint), resumeStepOffset=2,
                  exportRoot=str(tmp_path/'resumed'))
    monkeypatch.setattr(module, 'densityIntegral', lambda *args, **kwargs: None)
    old = run(dambreakCase, **opts, nSteps=4, exportRoot=str(tmp_path/'legacy'))
    for name, result in [('modern', full), ('resumed', resumed), ('legacy', old)]:
        assert not result.diverged
        print(scheme_name, name, 'wall_s', result.wallTime, 'step_ms', result.series('stepTime_ms').tolist(), flush=True)
    for other in (resumed, old):
        for name in ('positions', 'velocities', 'densities', 'pressures'):
            torch.testing.assert_close(getattr(full.state.state, name), getattr(other.state.state, name),
                rtol=0 if other is resumed else TOL, atol=0 if other is resumed else TOL)
