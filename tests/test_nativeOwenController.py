"""Owen fused pointwise update against independent Torch controller composition."""
from dataclasses import replace
import os
import pytest
import torch

from warpSPH.modules.adaptiveSupport.owenLUT import computeOwen
from warpSPH.modules.adaptiveSupport.optimalSupportOwen import computeNewSupport
from warpSPH.modules.adaptiveSupport.native.nt_update import update

DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


def table(dtype=torch.float32):
    result = computeOwen.__new__(computeOwen)
    result.dim = 2
    result.LUT = [
        torch.tensor([2., 2.5, 3., 3.25, 4., 6.], dtype=dtype),
        [torch.zeros(6, dtype=dtype)],
        [torch.tensor([-2., -1., 0., 0., 1., 3.], dtype=dtype)],
        [torch.zeros(6, dtype=dtype)]]
    result._nativeSupportTables = {}
    return result


def reference(lut, psi, supports, target, minimum, maximum):
    nh = lut.fromPsiH(psi).to(supports.dtype)
    return computeNewSupport(target, nh, supports).clamp(min=minimum*.25, max=maximum*4.)


@pytest.mark.parametrize('moment_dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('support_dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('target', [1., 4., 12.])
def test_lookup_ties_range_clamps_and_intermediate_precision(moment_dtype, support_dtype, target):
    lut = table()
    psi = torch.tensor([-float('inf'), -5., -2., -1., -.1, 0., .1, 1., 2., 3.,
                        5., float('inf'), float('nan')], device=DEVICE, dtype=moment_dtype)
    supports = torch.linspace(.01, 2., len(psi), device=DEVICE, dtype=support_dtype)
    lower, upper = supports.new_tensor(.1), supports.new_tensor(.3)
    expected = reference(lut, psi, supports, target, lower, upper)
    actual = lut.updateSupports(psi, supports, target, lower, upper)
    eps = torch.finfo(support_dtype).eps
    # Rounding through the moment dtype is part of the reference composition.
    torch.testing.assert_close(actual, expected, rtol=8*eps, atol=8*eps, equal_nan=True)


def test_cache_tracks_mutation_replacement_and_empty_updates():
    lut = table()
    psi = torch.tensor([-.2, .5, 2.], device=DEVICE)
    h = torch.ones_like(psi)
    lo, hi = h.min(), h.max()
    for action in ('initial', 'mutate', 'replace'):
        if action == 'mutate':
            lut.LUT[0].add_(.3)
            lut.LUT[2][0].add_(.2)
        elif action == 'replace':
            lut.LUT[0] = lut.LUT[0].double() + .4
        actual = lut.updateSupports(psi, h, 4., lo, hi)
        torch.testing.assert_close(actual, reference(lut, psi, h, 4., lo, hi), rtol=1e-6, atol=1e-7)
    assert lut.updateSupports(psi[:0], h[:0], 4., lo, hi).shape == (0,)


def test_native_update_rejects_derivatives_and_invalid_metadata():
    psi = torch.ones(3, device=DEVICE)
    h = torch.ones_like(psi)
    knots = torch.tensor([0., 2.], device=DEVICE, dtype=torch.float64)
    values = knots + 2.
    lo, hi = h.min(), h.max()
    with pytest.raises(NotImplementedError, match='forward-only'):
        update(psi.requires_grad_(), h, knots, values, 4., lo, hi)
    psi = psi.detach()
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(h, torch.ones_like(h))
        with pytest.raises(NotImplementedError, match='forward-mode'):
            update(psi, dual, knots, values, 4., lo, hi)
    with pytest.raises(RuntimeError, match='psiH'):
        update(psi[:2], h, knots, values, 4., lo, hi)
    with pytest.raises(RuntimeError, match='at least two'):
        update(psi, h, knots[:1], values[:1], 4., lo, hi)


@pytest.mark.skipif(not DEVICE.startswith('cuda'), reason='CUDA graph and caller stream')
def test_caller_stream_graph_replays_changed_inputs_without_warp():
    import warp as wp
    lut = table()
    psi = torch.tensor([-.2, .5, 2.], device=DEVICE)
    h = torch.ones_like(psi)
    lo, hi = h.min(), h.max()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    original = wp.launch
    def forbidden(*args, **kwargs):
        raise AssertionError('native Owen update launched Warp')
    wp.launch = forbidden
    try:
        with torch.cuda.stream(stream):
            lut.updateSupports(psi, h, 4., lo, hi)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = lut.updateSupports(psi, h, 4., lo, hi)
            for value in (.1, 1.5):
                psi.fill_(value)
                graph.replay()
                expected = reference(lut, psi, h, 4., lo, hi)
                torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-7)
        torch.cuda.current_stream().wait_stream(stream)
    finally:
        wp.launch = original


def test_complete_crk_steps_match_reference_controller(monkeypatch):
    import warpSPH.modules.adaptiveSupport.optimalSupportOwen as owen
    from test_crkSharedWork import configured, patterned, assert_matching, case
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'native')
    def configure(ctx):
        if case.configureScheme:
            case.configureScheme(ctx)
        ctx.schemeConfig.adaptiveSupportIterations = 3
    fixture = replace(case, buildSystem=patterned, configureScheme=configure)
    native = configured('recompute').run(fixture)
    def torch_update(lut, psi, target, supports, minimum, maximum, verbose=False):
        return reference(lut, psi, supports, target, minimum, maximum)
    monkeypatch.setattr(owen, 'updateSupportFromPsi', torch_update)
    control = configured('recompute').run(fixture)
    assert_matching(control, native)
    torch.testing.assert_close(control.state.state.UIDs, native.state.state.UIDs, rtol=0, atol=0)
