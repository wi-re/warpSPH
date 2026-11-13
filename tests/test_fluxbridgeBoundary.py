"""Construction-only FluxBridge migration, with the old provider as control.

The repeated two/four-step simulations intentionally omit video. These are
numerical/lifecycle fixtures, not performance or long-horizon qualification.
"""
from copy import copy
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip('warpSPHBoundaries')
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.scene import AnalyticBoundary, Body, BoxRep, Scene, WallOutput
from warpSPHCore import KernelFunctions, ParticleState
from warpSPHCore._backend import BACKEND
from warpSPH.boundary.provider import buildBoundaryProvider, bindBodies
from warpSPH.configurations.region import RegionType
from warpSPH.evaluation.nativeLayout import _validate_provider
from warpSPH.native import backend


def regions(bodies):
    return [NS(type=RegionType.Boundary, representation=b) for b in bodies]


@pytest.mark.parametrize('frontend', ['warp', 'native'])
@pytest.mark.parametrize('boundary', ['warp', 'native'])
def test_explicit_backend_and_box_policy(monkeypatch, frontend, boundary):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', frontend)
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', boundary)
    bodies = [Body(bodyId=9, reps=[BoxRep((0., 0.), (1., 1.))]),
              Body(bodyId=7, reps=[BoxRep((2., 0.), (3., 1.))])]
    provider = buildBoundaryProvider(regions(bodies), 'cpu')
    assert type(provider) is fb.SceneBoundary.provider_type()
    assert provider.backend == boundary
    assert provider.box_mode == ('polygon' if frontend == boundary == 'native' else 'table')
    assert provider.bodies == bodies and [b.bodyId for b in bodies] == [0, 1]
    assert buildBoundaryProvider([], 'cpu') is None
    assert buildBoundaryProvider([NS(type=RegionType.Boundary, representation=None)], 'cpu') is None
    assert buildBoundaryProvider([NS(type=RegionType.Fluid, representation=bodies[0])], 'cpu') is None


def test_exact_provider_allowlist_and_copy():
    scene = Scene([Body(reps=[BoxRep((0., 0.), (1., 1.))])], 'cpu')
    selected = 'native' if os.environ.get('WARPSPHBOUNDARIES_BACKEND') == 'native' else 'warp'
    for provider in (AnalyticBoundary(scene), fb.SceneBoundary(scene, backend=selected, box_mode='table')):
        _validate_provider(provider)
        other = copy(provider)
        _validate_provider(other)
        assert type(other) is type(provider)
        assert other.scene is provider.scene and other._layouts is provider._layouts
        class Unknown(type(provider)):
            pass
        with pytest.raises(ValueError, match='audited'):
            _validate_provider(Unknown(scene, **(dict(backend=selected) if isinstance(provider, fb.SceneBoundary) else {})))


native = pytest.mark.skipif(BACKEND != 'native' or backend() != 'native', reason='native stack required')


@native
@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('kernel', [KernelFunctions.Wendland2, KernelFunctions.Wendland4])
def test_channels_motion_periodicity_and_rebuild(monkeypatch, periodic, kernel):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', 'native')
    body = Body(center=(0., 0.), reps=[BoxRep((-.2, -.4), (.2, .4))])
    domain = NS(min=torch.tensor([-1., -1.]), max=torch.tensor([1., 1.]), periodic=[True, False])
    provider = buildBoundaryProvider(regions([body]), 'cpu', domain=domain if periodic else None, support=.5)
    old = AnalyticBoundary(provider.scene, box_mode='polygon')
    x = torch.tensor([[.25, .1], [-.3, -.1], [.8, 0.]], dtype=torch.float64)
    h = torch.full((len(x),), .5, dtype=x.dtype)
    ps = ParticleState(positions=x, supports=h, masses=torch.ones_like(h), densities=torch.ones_like(h),
                       kinds=torch.zeros(len(x), dtype=torch.int32))
    rb = NS(representation=body, centerOfMass=x.new_tensor([0., 0.]), orientation=x.new_tensor(.03),
            linearVelocity=x.new_tensor([.2, -.1]), angularVelocity=x.new_tensor(.4))
    axes = x.new_tensor([[1., 0.]]).expand_as(x).contiguous()
    a1 = x.new_tensor([.7, -1.3]).expand(1, len(x), 2).contiguous()
    first = None
    for changed in (False, True):
        if changed:
            x.add_(.013)
            h.mul_(.94)
            rb.centerOfMass.add_(.02)
            rb.orientation.add_(.07)
            body.reps[0].hi.add_(.01)
        bindBodies(provider, [rb])
        assert body.center is rb.centerOfMass
        assert body.linearVelocity is rb.linearVelocity
        actual = provider.aggregate(ps, .5, kernel, laplacian=True)
        expected = old.aggregate(ps, .5, kernel, laplacian=True)
        assert set(actual.out) == {'lam', 'G', 'Cov', 'cover', 'lap', 'tens'}
        for name in expected.out:
            torch.testing.assert_close(actual.out[name], expected.out[name], rtol=0, atol=0)
        if first is None:
            first = actual.out['lam'].clone()
        else:
            assert not torch.equal(first, actual.out['lam'])
        for requests, options in [((WallOutput('m1', 0, 'm1'),), {}),
                                  ((WallOutput('A', 0, 'a1g1'),), dict(a1=a1))]:
            for name, value in expected.evaluate(requests, **options).items():
                torch.testing.assert_close(actual.evaluate(requests, **options)[name], value, rtol=0, atol=0)
        for method, args in [('cone_area', (axes, .7)), ('dir_extreme', (axes[None],))]:
            torch.testing.assert_close(getattr(actual, method)(*args), getattr(expected, method)(*args), rtol=0, atol=0)
        for a, b in zip(provider.signed_distance(x, want_body=True), old.signed_distance(x, want_body=True)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        copied = provider.aggregate(ps, .5, kernel, laplacian=True)
        copied.copy_from(actual)
        copied.reset_derived()
        for name, value in actual.out.items():
            torch.testing.assert_close(copied.out[name], value, rtol=0, atol=0)
        rebuilt = fb.SceneBoundary(provider.scene, backend='native', box_mode='polygon').aggregate(ps, .5, kernel, laplacian=True)
        for name, value in actual.out.items():
            torch.testing.assert_close(rebuilt.out[name], value, rtol=0, atol=0)
        if periodic:
            ps.positions = x + x.new_tensor([2., 0.])
            image = provider.aggregate(ps, .5, kernel, laplacian=True)
            for name, value in actual.out.items():
                torch.testing.assert_close(image.out[name], value, rtol=1e-9, atol=1e-9)
            ps.positions = x
    if periodic:
        with pytest.raises(ValueError):
            buildBoundaryProvider(regions([body]), 'cpu', domain=domain, support=1.1)
    with pytest.raises(NotImplementedError, match='fixed adjacency'):
        provider.aggregate(ps, .5, kernel, fixedAdjacency=False)


def legacy_constructor(scene, *, backend, box_mode):
    """Matched control: only the provider constructor changes."""
    assert backend == ('native' if os.environ.get('WARPSPHBOUNDARIES_BACKEND') == 'native' else 'warp')
    return AnalyticBoundary(scene, box_mode=box_mode)


# The control changes construction only; layout/checkpoint type validation keeps
# the same concrete allowlist while the frontend constructor is patched.
legacy_constructor.provider_type = fb.SceneBoundary.provider_type


@native
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph replay requires CUDA')
def test_selected_aggregate_graph_replay_matches_legacy(capture_without_device_gc, monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', 'native')
    dtype = getattr(torch, os.environ.get('warpSPHCore_PRECISION', 'float32'))
    body = Body(reps=[BoxRep((-.2, -.4), (.2, .4), dtype=dtype)], dtype=dtype)
    provider = buildBoundaryProvider(regions([body]), 'cuda')
    old = AnalyticBoundary(provider.scene, box_mode=provider.box_mode)
    x = torch.tensor([[.25, .1], [-.3, -.1]], device='cuda', dtype=dtype)
    h = x.new_full((len(x),), .5)
    ps = ParticleState(positions=x, supports=h, masses=torch.ones_like(h), densities=torch.ones_like(h),
                       kinds=torch.zeros(len(x), device='cuda', dtype=torch.int32))
    for _ in range(3):
        provider.aggregate(ps, .5, laplacian=True)
        old.aggregate(ps, .5, laplacian=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = provider.aggregate(ps, .5, laplacian=True)
        expected = old.aggregate(ps, .5, laplacian=True)
    before = actual.out['lam'].clone()
    x.add_(.013)
    body.center.add_(.02)
    graph.replay()
    assert not torch.equal(before, actual.out['lam'])
    eager = provider.aggregate(ps, .5, laplacian=True)
    for name, value in expected.out.items():
        torch.testing.assert_close(actual.out[name], value, rtol=0, atol=0)
        torch.testing.assert_close(actual.out[name], eager.out[name], rtol=0, atol=0)


@native
def test_physical_scaling_and_wall_cache_match_legacy(monkeypatch):
    # This is the bitwise construction-bridge gate. Standalone operator parity
    # and scaling are tested separately in test_fluxbridgeMoments/Density.
    from warpSPH.modules.analyticBoundary import fluxbridgeDensity
    monkeypatch.setattr(fluxbridgeDensity, 'momentIntegrals', lambda *a, **k: None)
    monkeypatch.setattr(fluxbridgeDensity, 'laplacianIntegral', lambda *a, **k: None)
    monkeypatch.setattr(fluxbridgeDensity, 'wallIntegrals', lambda *a, **k: None)
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', 'native')
    from warpSPH.runner import prepareContext, CaseSpec
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPH.modules.analyticBoundary import evaluateWall
    spec = CaseSpec(scheme='deltaSPH', device='cpu', nx=8,
                    params=dict(dambreakCase.params, wallRepresentation='analytic'))
    ctx = prepareContext(dambreakCase, spec)
    system = dambreakCase.buildSystem(ctx)
    sc, state = ctx.schemeConfig, system.state
    provider = sc.boundaryProvider
    old = AnalyticBoundary(provider.scene, box_mode=provider.box_mode)
    old.rigidBodies = provider.rigidBodies
    gravity = state.positions.new_tensor([.3, -2.])
    with torch.no_grad():
        for wm, rho0 in ((.37, 3.), (1.6, 7.)):
            sc.analyticWallMass = wm
            sc.fluid.restDensity = rho0
            actual = evaluateWall(provider, state, ctx.config, sc, gravity)
            assert evaluateWall(provider, state, ctx.config, sc, gravity) is actual
            expected = evaluateWall(old, state, ctx.config, sc, gravity)
            for name in ('lam', 'G', 'A', 'near', 'omega'):
                torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
            torch.testing.assert_close(actual.G, wm * actual.agg.out['G'], rtol=0, atol=0)
            field = rho0 * (gravity[None, None, :] - actual.kin.acceleration)
            raw = actual.agg.evaluate((WallOutput('A', 0, 'a1g1'),), a1=field)['A']
            torch.testing.assert_close(actual.A, wm * raw, rtol=0, atol=0)
            state.supports.mul_(.99)
            state.positions.add_(.001)
            sc.rigidBodies[0].centerOfMass.add_(.002)
            changed = evaluateWall(provider, state, ctx.config, sc, gravity)
            assert changed is not actual
            provider._wallCache = None
            fresh = evaluateWall(provider, state, ctx.config, sc, gravity)
            for name in ('lam', 'G', 'A', 'near'):
                torch.testing.assert_close(getattr(changed, name), getattr(fresh, name), rtol=0, atol=0)


@native
@pytest.mark.parametrize('dynamic', [False, True])
def test_active_contact_loads_and_first_order_products_match_legacy(monkeypatch, dynamic):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', 'native')
    from test_nativeAnalyticImpactAD import controls, impact_trajectory
    base = {}
    results = []
    for constructor in (fb.SceneBoundary, legacy_constructor):
        with monkeypatch.context() as patch:
            patch.setattr(fb, 'SceneBoundary', constructor)
            control = controls().requires_grad_()
            direction = control.new_tensor([.03, -.02, .01, .02, .01, .01, .02, -.01, .03])
            output, mask = impact_trajectory(control, dynamic, base, boxes=True)
            reverse = torch.autograd.grad(output.sum(), control)[0]
            with torch.autograd.forward_ad.dual_level():
                result, dual_mask = impact_trajectory(torch.autograd.forward_ad.make_dual(control, direction), dynamic, base, boxes=True)
                primal, tangent = torch.autograd.forward_ad.unpack_dual(result)
            torch.testing.assert_close(primal, output, rtol=0, atol=0)
            assert torch.equal(mask, dual_mask)
            results.append((output.detach(), mask, reverse, tangent.detach()))
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@native
def test_matched_simulation_and_cross_provider_restart(monkeypatch, tmp_path):
    # Isolate construction/type/checkpoint compatibility from evaluation ports.
    from warpSPH.modules.analyticBoundary import fluxbridgeDensity
    monkeypatch.setattr(fluxbridgeDensity, 'momentIntegrals', lambda *a, **k: None)
    monkeypatch.setattr(fluxbridgeDensity, 'laplacianIntegral', lambda *a, **k: None)
    monkeypatch.setattr(fluxbridgeDensity, 'wallIntegrals', lambda *a, **k: None)
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', 'native')
    from warpSPH.runner import run
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    def execute(name, steps, constructor, resume=None):
        with monkeypatch.context() as patch:
            patch.setattr(fb, 'SceneBoundary', constructor)
            result = run(dambreakCase, scheme='deltaSPH', device='cpu', nx=8, nSteps=steps,
                maxDt=1e-4, dt=1e-4, adaptiveDt=False, neighborBackend='native', execution='eager',
                particleOrder='morton', cudaGraph=False, plot=False, video=False, show=False, quiet=True,
                progress=True, pipelineOutputs=False, store=True, storeMode='states', storeInterval=1,
                exportRoot=str(tmp_path/name), params=dict(wallRepresentation='analytic', targetDt=1e-4),
                **(dict(resumeFrom=str(resume), resumeStepOffset=2) if resume else {}))
        assert not result.diverged
        print(name, 'wall_s', result.wallTime, 'step_ms', result.series('stepTime_ms').tolist(), flush=True)
        return result
    bridge = fb.SceneBoundary
    full = execute('bridge', 4, bridge)
    old = execute('legacy', 4, legacy_constructor)
    first = execute('legacy-first', 2, legacy_constructor)
    resumed = execute('bridge-resumed', 2, bridge, Path(first.exportPath)/'trajectory/finalState.h5')
    from warpSPH.evaluation.nativeLayout import HISTORY_ROWS
    def identical(a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
        elif hasattr(a, '__dataclass_fields__'):
            for name in a.__dataclass_fields__:identical(getattr(a, name), getattr(b, name))
        else:assert a == b
    for control in (old, resumed):
        assert full.state.t == control.state.t
        identical(full.state.state, control.state.state)
        for name in (*HISTORY_ROWS, 'dtPrev', 'deltaStages'):
            if hasattr(full.state, name):identical(getattr(full.state, name), getattr(control.state, name))
        for a, b in zip(full.ctx.schemeConfig.rigidBodies, control.ctx.schemeConfig.rigidBodies):
            for name in ('centerOfMass', 'orientation', 'linearVelocity', 'angularVelocity', 'load'):
                identical(getattr(a, name), getattr(b, name))
    assert type(full.ctx.schemeConfig.boundaryProvider) is bridge.provider_type()
    assert type(resumed.ctx.schemeConfig.boundaryProvider) is bridge.provider_type()
