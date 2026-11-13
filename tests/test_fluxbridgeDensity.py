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


def test_density_does_not_initialize_legacy_coefficient_plans(monkeypatch):
    from warpSPHBoundaries.native import edge
    from warpSPHBoundaries.edge import channel_plan
    state, config, scheme = fixture()
    expected = density(state, config, legacy(scheme))
    def forbidden(*a, **k):raise AssertionError('modern density initialized a legacy edge plan')
    monkeypatch.setattr(edge, '_plan', forbidden)
    monkeypatch.setattr(edge, 'build_plan', forbidden)
    monkeypatch.setattr(edge, 'build_cheb_plan', forbidden)
    monkeypatch.setattr(channel_plan, 'build_cheb_plan', forbidden)
    torch.testing.assert_close(density(state, config, scheme), expected, atol=TOL, rtol=TOL)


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


def test_collected_status_keeps_each_evaluation_and_rejects_before_acceptance(monkeypatch):
    from warpSPH.utils.stepDecisions import collectStepDecisions
    from warpSPH.utils.cudaGraph import GraphedIntegratorStep
    state, config, scheme = fixture()
    density(state, config, scheme)
    step = scheme.boundaryProvider._fluxbridgeDensity.step
    def forbidden():raise AssertionError('deferred evaluation read status on the host')
    monkeypatch.setattr(step, 'check_status', forbidden)
    support = state.supports.clone()
    with collectStepDecisions() as decisions:
        state.supports = -support
        density(state, config, scheme)
        state.supports = support
        valid = density(state, config, scheme)
    assert len(decisions) == 2
    assert decisions[0].values.data_ptr() != decisions[1].values.data_ptr()
    assert int(decisions[0].values[0]) != 0 and int(decisions[1].values[0]) == 0
    assert decisions[1].redo(decisions[1].values.cpu().tolist()) is False
    torch.testing.assert_close(valid, density(state, config, legacy(scheme)), atol=TOL, rtol=TOL)
    # Exercise the actual solver checkpoint ordering: invalid geometry must
    # raise before replay results or body loads are materialized/accepted.
    integrator = GraphedIntegratorStep(None, None)
    monkeypatch.setattr(integrator, '_materialize', lambda *a: pytest.fail('accepted a failed density stage'))
    pending = torch.cat([state.supports.new_zeros(2)] + [d.values.to(DTYPE) for d in decisions])
    with pytest.raises(ValueError, match='positive supports'):
        integrator._finishReplay({'decisions': decisions}, None, None, None, None, pending)
    # Overflow remains a hard resource error, including when a later stage
    # would overwrite the same reusable status buffer.
    tiny = step.evaluator.simulation(len(state.positions), 0)
    with collectStepDecisions() as overflow:
        module._Density.apply(tiny, state.positions, support, ((), None, None), False)
    with pytest.raises(OverflowError, match='capacity is 0'):
        overflow[0].redo(overflow[0].values.cpu().tolist())


@pytest.mark.parametrize('change', ['bounds', 'replacement', 'motion', 'pose_storage'])
def test_collected_status_rejects_stale_scope_and_owns_workspace(change):
    import gc
    import weakref
    from warpSPH.utils.stepDecisions import collectStepDecisions
    state, config, scheme = fixture()
    provider = scheme.boundaryProvider
    with collectStepDecisions() as decisions:
        density(state, config, scheme)
    old = weakref.ref(provider._fluxbridgeDensity.step)
    rep = provider.bodies[0].reps[0]
    rb = scheme.rigidBodies[0]
    if change == 'bounds':rep.hi.add_(.01)
    if change == 'replacement':rep.hi = rep.hi.clone()
    if change == 'motion':rb.linearVelocity = rb.linearVelocity.clone()
    if change == 'pose_storage':rb.centerOfMass = rb.centerOfMass.clone()
    del provider._fluxbridgeDensity
    density(state, config, scheme)
    gc.collect()
    assert old() is not None and old() is not provider._fluxbridgeDensity.step
    with pytest.raises(RuntimeError, match='scope changed; recreate'):
        decisions[0].redo(decisions[0].values.cpu().tolist())


def test_failed_preparation_never_changes_route_on_retry(monkeypatch):
    state, config, scheme = fixture()
    rep = scheme.boundaryProvider.bodies[0].reps[0]
    rep.hi.copy_(rep.lo - 1)
    def forbidden(*args, **kwargs):raise AssertionError('failed preparation silently used Scene')
    monkeypatch.setattr(scheme.boundaryProvider, 'aggregate', forbidden)
    for _ in range(2):
        with pytest.raises(ValueError, match='rectangle bounds'):
            density(state, config, scheme)


@pytest.mark.parametrize('scope', ['support', 'moving', 'dynamic', 'shape_ad', 'table', 'legacy', 'periodic', 'conditioned_triangle', 'mixed'])
def test_unported_scopes_keep_scene_route(scope, monkeypatch):
    state, config, scheme = fixture()
    provider = scheme.boundaryProvider
    if scope == 'moving':scheme.rigidBodies[0].linearVelocity[0] = .1
    if scope == 'dynamic':scheme.rigidBodies[0].dynamic = True
    if scope == 'shape_ad':provider.bodies[0].reps[0].hi.requires_grad_()
    if scope == 'table':provider.box_mode = 'table'
    if scope == 'legacy':provider = scheme.boundaryProvider = legacy(scheme).boundaryProvider
    if scope == 'periodic':provider.bodies[0].periodic = object()
    if scope == 'conditioned_triangle':
        from warpSPHBoundaries.scene import SurfaceRep
        provider.bodies[0].reps=[SurfaceRep.polygon([[-.5,-.4],[.5,-.4],[0.,.4]])]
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


@pytest.mark.skipif(not DEVICE.startswith('cuda'), reason='CUDA whole-step admission guard')
def test_outer_capture_retains_existing_scene_admission(capture_without_device_gc, monkeypatch):
    from warpSPH.utils.stepDecisions import collectStepDecisions
    from warpSPH.utils.cudaGraph import _OUTER_CAPTURE
    state, config, scheme = fixture()
    density(state, config, scheme)
    step = scheme.boundaryProvider._fluxbridgeDensity.step
    def forbidden(*a, **k):raise AssertionError('whole step entered the component-only workspace')
    monkeypatch.setattr(step, 'update', forbidden)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    _OUTER_CAPTURE[0] = True
    try:
        with collectStepDecisions() as decisions, torch.cuda.graph(graph):
            result = module.densityIntegral(scheme.boundaryProvider, state, config.kernel, .35)
    finally:
        _OUTER_CAPTURE[0] = False
    assert result is None and not decisions


@pytest.mark.skipif(not DEVICE.startswith('cuda'), reason='CUDA capture status/replay')
def test_collected_capture_changed_inputs_failure_and_recovery(capture_without_device_gc, monkeypatch):
    from warpSPH.utils.stepDecisions import collectStepDecisions
    state, config, scheme = fixture()
    old = legacy(scheme)
    density(state, config, scheme)  # Prepare immutable geometry and motion eligibility.
    step = scheme.boundaryProvider._fluxbridgeDensity.step
    def forbidden(*a, **k):raise AssertionError('collected capture entered Scene or read status')
    monkeypatch.setattr(step, 'check_status', forbidden)
    monkeypatch.setattr(scheme.boundaryProvider, 'aggregate', forbidden)
    first = state.supports
    second = first.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with collectStepDecisions() as decisions, torch.cuda.graph(graph):
        a = density(state, config, scheme)
        state.supports = second
        b = density(state, config, scheme)
    assert len(decisions) == 2
    for invalid in ('support', 'query', None):
        first.fill_(.31)
        second.fill_(.31)
        state.positions.copy_(state.positions.new_tensor([[.42, .09], [-.4, .11], [.37, .3], [.01, .01], [.8, .8]]))
        scheme.rigidBodies[0].centerOfMass.add_(.001)
        if invalid == 'support':first[0] = -1
        if invalid == 'query':state.positions[0, 0] = float('nan')
        graph.replay()
        if invalid is not None:
            with pytest.raises(ValueError, match='positive supports'):
                decisions[0].redo(decisions[0].values.cpu().tolist())
        else:
            assert decisions[0].redo(decisions[0].values.cpu().tolist()) is False
            torch.testing.assert_close(a, density(state, config, old), atol=TOL, rtol=TOL)
            torch.testing.assert_close(b, a, atol=0, rtol=0)
        if invalid == 'support':
            assert decisions[1].redo(decisions[1].values.cpu().tolist()) is False
            torch.testing.assert_close(b, density(state, config, old), atol=TOL, rtol=TOL)
    # Replacing prepared geometry cannot silently replay the frozen polygon.
    scheme.boundaryProvider.bodies[0].reps[0].hi.add_(.01)
    graph.replay()
    with pytest.raises(RuntimeError, match='scope changed; recreate'):
        decisions[0].redo(decisions[0].values.cpu().tolist())


@pytest.mark.parametrize('scheme_name', ['deltaSPH', 'iisph', 'dfsph', 'dfsphPredictor', 'dfsphShift'])
@pytest.mark.parametrize('shifting', [None, False])
def test_matched_short_simulation_and_restart(tmp_path, scheme_name, monkeypatch, shifting, *, two_boxes=False, case_override=None, expected_bodies=None, expect_modern=True):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPH.runner import run
    if case_override is not None:dambreakCase=case_override
    opts = dict(scheme=scheme_name, device=DEVICE, nx=8, dt=1e-4, maxDt=1e-4, adaptiveDt=False,
        neighborBackend='native', execution='eager', cudaGraph=False, particleOrder='morton',
        plot=False, video=False, quiet=True, progress=True, show=False, pipelineOutputs=False,
        store=True, storeMode='states', storeInterval=1, params=dict(wallRepresentation='analytic',shifting=shifting))
    if two_boxes:
        opts['params'].update(obstacleActive=True,obstacleType='squareMiddle',maxExtent=.375,offsetX=-1.25,aoa=11.)
    original = module.densityIntegral
    original_moments = module.momentIntegrals
    original_laplacian = module.laplacianIntegral
    original_wall = module.wallIntegrals
    observed = []
    observed_moments = []
    observed_laplacian = []
    workspaces = []
    # Observe contracts at their shared provider boundary, rather than keying
    # the coverage claim on module names (the "IISPH" geometry also serves DFSPH).
    from warpSPHBoundaries.fluxbridge import SceneBoundary
    provider_type = SceneBoundary.provider_type()
    aggregate = provider_type.aggregate
    contracts = set()
    profile_contracts = []
    profiles = provider_type.profiles
    def traced_profiles(self, *args, **kwargs):
        profile_contracts.append(kwargs['profiles'])
        return profiles(self, *args, **kwargs)
    monkeypatch.setattr(provider_type, 'profiles', traced_profiles)
    def traced(self, *args, **kwargs):
        contracts.add((kwargs.get('lean', False), kwargs.get('laplacian', False)))
        return aggregate(self, *args, **kwargs)
    monkeypatch.setattr(provider_type, 'aggregate', traced)
    def modern(*args, **kwargs):
        result = original(*args, **kwargs)
        if result is not None:
            observed.append(1)
            workspaces.append(args[0]._fluxbridgeDensity.step)
        return result
    def modern_moments(*args, **kwargs):
        result = original_moments(*args, **kwargs)
        if result is not None:
            observed_moments.append(args[0]._fluxbridgeDensity.step)
        return result
    def modern_laplacian(*args, **kwargs):
        result = original_laplacian(*args, **kwargs)
        if result is not None:
            observed_laplacian.append(args[0]._fluxbridgeDensity.step)
        return result
    def modern_wall(*args, **kwargs):
        result = original_wall(*args, **kwargs)
        if result is not None:
            observed_moments.append(args[0]._fluxbridgeDensity.step)
            observed_laplacian.append(args[0]._fluxbridgeDensity.step)
        return result
    monkeypatch.setattr(module, 'wallIntegrals', modern_wall)
    monkeypatch.setattr(module, 'laplacianIntegral', modern_laplacian)
    monkeypatch.setattr(module, 'densityIntegral', modern)
    monkeypatch.setattr(module, 'momentIntegrals', modern_moments)
    full = run(dambreakCase, **opts, nSteps=4, exportRoot=str(tmp_path/'modern'))
    if expect_modern:
        assert observed_laplacian  # Shared mirror viscosity selects the canonical contract.
        assert all(step is observed_laplacian[-1] for step in observed_laplacian[-4:])
        assert not contracts  # No old full/lean aggregate requests in the selected scope.
        if scheme_name == 'deltaSPH':
            assert profile_contracts and all(p in ((),('tens',)) for p in profile_contracts)
            if shifting is False:assert all(p == () for p in profile_contracts)
            else:assert ('tens',) in profile_contracts
        else:
            assert not profile_contracts
        assert observed_moments  # The shared W contract is consumed in all five entries.
        assert all(step is observed_moments[-1] for step in observed_moments[-4:])
        # Delta-SPH evolves continuity and consumes density within its full wall
        # bundle. Its unchanged path is a matrix entry, not a migrated-density claim.
        if scheme_name == 'deltaSPH':
            assert not observed
        else:
            assert observed
            assert all(step is workspaces[-1] for step in workspaces[-4:])
    else:
        assert contracts  # Explicitly retained precision/geometry policy.
    from warpSPH.evaluation.nativeLayout import config_view
    provider = full.ctx.schemeConfig.boundaryProvider
    workspace = getattr(provider, '_fluxbridgeDensity', None)
    if expect_modern:assert len(workspace.steps)==(expected_bodies if expected_bodies is not None else (2 if two_boxes else 1))
    if two_boxes and expect_modern:
        from warpSPH.boundary import bindBodies
        bindBodies(provider,provider.rigidBodies,dtype=provider.compute_dtype(full.state.state))
        active=original_moments(provider,full.state.state,full.ctx.config.kernel,.55)
        assert all(active.out['lam'][i].abs().sum()>0 for i in range(1,len(workspace.steps))), 'every obstacle must affect the numerical control'
    if not expect_modern:
        from warpSPH.boundary import bindBodies
        bindBodies(provider,provider.rigidBodies,dtype=provider.compute_dtype(full.state.state))
        assert original_moments(provider,full.state.state,full.ctx.config.kernel,.55) is None
    _, copied = config_view(full.ctx.config, full.ctx.schemeConfig, full.state.state)
    assert not hasattr(copied.boundaryProvider, '_fluxbridgeDensity')
    assert getattr(provider, '_fluxbridgeDensity', None) is workspace
    assert len(copied.boundaryProvider.bodies)==len(provider.bodies)
    assert all(b is rb.representation for b,rb in zip(copied.boundaryProvider.bodies,copied.rigidBodies))
    checkpoint = Path(full.exportPath)/'trajectory/state_0001.h5'
    resumed = run(dambreakCase, **opts, nSteps=2, resumeFrom=str(checkpoint), resumeStepOffset=2,
                  exportRoot=str(tmp_path/'resumed'))
    monkeypatch.setattr(module, 'densityIntegral', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'momentIntegrals', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'laplacianIntegral', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'wallIntegrals', lambda *args, **kwargs: None)
    old = run(dambreakCase, **opts, nSteps=4, exportRoot=str(tmp_path/'legacy'))
    for name, result in [('modern', full), ('resumed', resumed), ('legacy', old)]:
        assert not result.diverged
        print(scheme_name, name, 'wall_s', result.wallTime, 'step_ms', result.series('stepTime_ms').tolist(), flush=True)
    for other in (resumed, old):
        for name in ('positions', 'velocities', 'densities', 'pressures'):
            torch.testing.assert_close(getattr(full.state.state, name), getattr(other.state.state, name),
                rtol=0 if other is resumed else TOL, atol=0 if other is resumed else TOL)

    # Complete restart owns particle fields, integrator/solver histories and
    # every body's state, beyond the primary numerical A/B field comparison.
    def identical(a,b):
        if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
        elif hasattr(a,'__dataclass_fields__'):
            for name in a.__dataclass_fields__:identical(getattr(a,name),getattr(b,name))
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for name in a:identical(a[name],b[name])
        else:assert a==b
    for name,value in vars(full.state.state).items():
        if isinstance(value,torch.Tensor):identical(value,getattr(resumed.state.state,name))
    from warpSPH.evaluation.nativeLayout import HISTORY_ROWS
    for name in (*HISTORY_ROWS,'dtPrev','deltaStages'):
        if hasattr(full.state,name):identical(getattr(full.state,name),getattr(resumed.state,name))
    for a,b in zip(provider.rigidBodies,resumed.ctx.schemeConfig.boundaryProvider.rigidBodies):
        for name in ('centerOfMass','orientation','linearVelocity','angularVelocity','load'):
            identical(getattr(a,name,None),getattr(b,name,None))
