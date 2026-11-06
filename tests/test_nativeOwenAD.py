"""Qualify the fused Owen operator's full local differentiation contract."""
import os
import pytest
import torch
from warpSPH.modules.adaptiveSupport.native.nt_update import update
from warpSPH.modules.adaptiveSupport.owenLUT import computeOwen, linearInterpolateLUT
from warpSPH.modules.adaptiveSupport.optimalSupportOwen import computeNewSupport

DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


def reference(psi, h, knots, values, minimum, maximum, target):
    nh = linearInterpolateLUT(values, psi.double(), knots).to(psi.dtype).to(h.dtype)
    return computeNewSupport(target, nh, h).clamp(min=minimum*.25, max=maximum*4)


def native(psi, h, knots, values, minimum, maximum, target):
    return update(psi, h, knots, values, target, minimum, maximum)


def fields(pd=torch.float64, hd=torch.float64, n=7):
    def t(x, dtype=hd):
        return torch.tensor(x, dtype=dtype, device=DEVICE)
    return (t([-.4, .27, .84, 1.35, 2.16, 2.7, 3.5][:n], pd),
            t([.01, .9, 1.2, .7, 1.3, .8, 8.][:n]),
            t([0., .7, 1.7, 3.], torch.float64),
            t([1.3, 2.2, 3.5, 4.7], torch.float64),
            t([.2]), t([.6]), t([2.8]))


def close(actual, expected, dtype=torch.float64):
    tol = 3e-5 if dtype == torch.float32 else 2e-12
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol, equal_nan=True)


@pytest.mark.parametrize('pd', [torch.float32, torch.float64])
@pytest.mark.parametrize('hd', [torch.float32, torch.float64])
@pytest.mark.parametrize('noncontiguous', [False, True])
def test_all_input_vjp_jvp_and_adjoint(pd, hd, noncontiguous):
    args = fields(pd, hd)
    if noncontiguous:
        args = tuple(torch.stack((a, a), -1)[:, 0] for a in args)
    args = tuple(a.requires_grad_() for a in args)
    bar = torch.linspace(-.7, 1.2, 7, device=DEVICE, dtype=hd)
    y = native(*args)
    expected = reference(*args)
    close(y, expected, hd)
    actual_vjp = torch.autograd.grad(y, args, bar)
    expected_vjp = torch.autograd.grad(expected, args, bar)
    for a, b in zip(actual_vjp, expected_vjp):
        close(a, b, torch.float32 if pd == torch.float32 or hd == torch.float32 else hd)
    directions = tuple(torch.linspace(.03, .11, a.numel(), device=DEVICE, dtype=a.dtype) for a in args)
    actual_jvp = torch.func.jvp(native, args, directions)[1]
    expected_jvp = torch.func.jvp(reference, args, directions)[1]
    close(actual_jvp, expected_jvp, torch.float32 if pd == torch.float32 or hd == torch.float32 else hd)
    close((actual_jvp*bar).sum().double(), sum((a.double()*d.double()).sum() for a, d in zip(actual_vjp, directions)),
          torch.float32 if pd == torch.float32 or hd == torch.float32 else hd)
    with torch.autograd.forward_ad.dual_level():
        duals = tuple(torch.autograd.forward_ad.make_dual(a, d) for a, d in zip(args, directions))
        close(torch.autograd.forward_ad.unpack_dual(native(*duals)).tangent, expected_jvp,
              torch.float32 if pd == torch.float32 or hd == torch.float32 else hd)


def test_gradcheck_gradgradcheck_and_finite_difference():
    args = tuple(a.requires_grad_() for a in fields(n=4))
    assert torch.autograd.gradcheck(native, args, check_forward_ad=True, check_batched_grad=True,
                                    check_batched_forward_grad=True)
    assert torch.autograd.gradgradcheck(native, args, check_fwd_over_rev=True,
                                       check_rev_over_rev=True)
    d = tuple(torch.full_like(a, .017) for a in args)
    j = torch.func.jvp(native, args, d)[1]
    plus = native(*(a+1e-5*b for a, b in zip(args, d)))
    minus = native(*(a-1e-5*b for a, b in zip(args, d)))
    torch.testing.assert_close(j, (plus-minus)/2e-5, rtol=1e-6, atol=1e-9)


def test_function_transforms_hessians_and_batched_products():
    args = fields(n=4)
    for transform in (torch.func.jacrev, torch.func.jacfwd):
        actual = transform(native, argnums=tuple(range(7)))(*args)
        expected = transform(reference, argnums=tuple(range(7)))(*args)
        for a, b in zip(actual, expected):
            close(a, b)
    def loss(fn):
        return lambda *a: fn(*a).square().sum()
    actual = torch.func.hessian(loss(native), argnums=(0, 2, 6))(*args)
    expected = torch.func.hessian(loss(reference), argnums=(0, 2, 6))(*args)
    for row, erow in zip(actual, expected):
        for a, b in zip(row, erow):
            close(a, b)
    batched = tuple(torch.stack((a, a+.01)) for a in args)
    close(torch.vmap(native)(*batched), torch.vmap(reference)(*batched))
    close(torch.vmap(native)(*(a[:0] for a in batched)), torch.vmap(reference)(*(a[:0] for a in batched)))
    # Third derivatives remain composable, including derivative w.r.t. cotangent.
    derivative = lambda fn: torch.func.jacrev(torch.func.hessian(loss(fn), argnums=0), argnums=0)(*args)
    close(derivative(native), derivative(reference))


@pytest.mark.parametrize('bounds', [(4., 1.), (8., .5), (float('nan'), 1.), (1., float('nan'))])
def test_nonsmooth_clamp_vjp_and_jvp_conventions(bounds):
    args = list(fields())
    args[4], args[5] = (args[1].new_tensor([b]) for b in bounds)
    args = tuple(a.requires_grad_() for a in args)
    bar = torch.ones_like(args[1])
    for a, b in zip(torch.autograd.grad(native(*args), args, bar), torch.autograd.grad(reference(*args), args, bar)):
        close(a, b)
    directions = tuple(torch.full_like(a, .13) for a in args)
    close(torch.func.jvp(native, args, directions)[1], torch.func.jvp(reference, args, directions)[1])


def test_lookup_knots_and_exact_clamp_boundaries():
    psi, h, k, v, lo, hi, target = fields()
    # Constant lookup and s=1 make raw exactly h, including equal clamp bounds.
    for lower, upper, hs in ((1., 3., [1., 3.]), (2., 2., [0., 2., 3.]), (2., 1., [0., 3.])):
        args = (k[:len(hs)], h.new_tensor(hs), k, torch.ones_like(v)*2,
                h.new_tensor([lower*4]), h.new_tensor([upper/4]), h.new_tensor([2.]))
        args = tuple(a.requires_grad_() for a in args)
        for a, b in zip(torch.autograd.grad(native(*args).sum(), args), torch.autograd.grad(reference(*args).sum(), args)):
            close(a, b)
        d = tuple(torch.full_like(a, .17) for a in args)
        close(torch.func.jvp(native, args, d)[1], torch.func.jvp(reference, args, d)[1])


def test_empty_single_input_grad_and_saved_tensor_mutation():
    args = fields(n=0)
    args = tuple(a.requires_grad_() for a in args)
    y = native(*args)
    assert y.shape == (0,)
    for a, b in zip(torch.autograd.grad(y.sum(), args), torch.autograd.grad(reference(*args).sum(), args)):
        close(a, b)
    args = list(fields())
    args[0].requires_grad_()
    y = native(*args)
    with torch.no_grad():
        args[0].add_(.1)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        y.sum().backward()


def test_table_cast_cache_does_not_retain_derivative_graphs():
    lut = computeOwen.__new__(computeOwen)
    lut.dim = 1
    lut._nativeSupportTables = {}
    psi, h, k, v, lo, hi, target = fields()
    # Float source columns force casts; repeat backward through each fresh cast.
    k, v = k.float().cpu().requires_grad_(), v.float().cpu().requires_grad_()
    lut.LUT = [v, [v], [k], [v]]
    for _ in range(2):
        y = lut.updateSupports(psi, h, target, lo, hi)
        expected = reference(psi, h, k.to(DEVICE).double(), v.to(DEVICE).double(), lo, hi, target)
        for a, b in zip(torch.autograd.grad(y.sum(), (k, v)), torch.autograd.grad(expected.sum(), (k, v))):
            close(a, b, torch.float32)
    assert not lut._nativeSupportTables
    def query(k, v):
        lut.LUT = [v, [v], [k], [v]]
        return lut.updateSupports(psi, h, target, lo, hi)
    d = (torch.ones_like(k)*.1, torch.ones_like(v)*.2)
    close(torch.func.jvp(query, (k, v), d)[1],
          torch.func.jvp(lambda k, v: reference(psi, h, k.to(DEVICE).double(), v.to(DEVICE).double(), lo, hi, target), (k, v), d)[1], torch.float32)


def test_repeated_local_controller_derivatives():
    args = tuple(a.requires_grad_() for a in fields(n=4))
    def recurrence(fn, *a):
        psi, h, k, v, lo, hi, target = a
        for _ in range(3):
            h = fn(psi*h, h, k, v, lo, hi, target)
        return h
    for a, b in zip(torch.autograd.grad(recurrence(native, *args).square().sum(), args),
                    torch.autograd.grad(recurrence(reference, *args).square().sum(), args)):
        close(a, b)


@pytest.mark.skipif(not DEVICE.startswith('cuda'), reason='CUDA graph and caller stream')
def test_derivative_current_stream_capture_replay_without_warp(monkeypatch, capture_without_device_gc):
    import warp as wp
    monkeypatch.setattr(wp, 'launch', lambda *a, **k: pytest.fail('Warp launch'))
    args = tuple(a.requires_grad_() for a in fields())
    d = tuple(torch.full_like(a, .13) for a in args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    def products():
        y = native(*args)
        return y, torch.autograd.grad(y.sum(), args), torch.func.jvp(native, args, d)[1]
    with torch.cuda.stream(stream):
        for _ in range(3):
            products()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = products()
        for shift in (.01, -.03):
            with torch.no_grad():
                args[0].add_(shift)
            graph.replay()
            expected_y = reference(*args)
            close(captured[0], expected_y)
            for a, b in zip(captured[1], torch.autograd.grad(expected_y.sum(), args)):
                close(a, b)
            close(captured[2], torch.func.jvp(reference, args, d)[1])
    torch.cuda.current_stream().wait_stream(stream)

@pytest.mark.parametrize('case', ['psi_extremes', 'zero_values', 'negative_values', 'duplicate_knots', 'nan_h', 'zero_target'])
def test_exceptional_arithmetic_matches_reference(case):
    args = list(fields())
    if case == 'psi_extremes':
        args[0] = args[0].new_tensor([float('-inf'), 0., .7, 1.7, 3., float('inf'), float('nan')])
    elif case == 'zero_values':
        args[3] = torch.zeros_like(args[3])
    elif case == 'negative_values':
        args[3] = -args[3]
    elif case == 'duplicate_knots':
        args[2] = torch.zeros_like(args[2])
    elif case == 'nan_h':
        args[1] = torch.full_like(args[1], float('nan'))
    else:
        args[6] = torch.zeros_like(args[6])
    args = tuple(a.requires_grad_() for a in args)
    close(native(*args), reference(*args))
    for a, b in zip(torch.autograd.grad(native(*args).sum(), args), torch.autograd.grad(reference(*args).sum(), args)):
        close(a, b)
    d = tuple(torch.full_like(a, .1) for a in args)
    close(torch.func.jvp(native, args, d)[1], torch.func.jvp(reference, args, d)[1])


def test_reverse_over_forward_and_single_input_gradients():
    args = tuple(a.requires_grad_() for a in fields(n=4))
    d = tuple(torch.full_like(a, .07) for a in args)
    def tangent(fn):
        with torch.autograd.forward_ad.dual_level():
            duals = tuple(torch.autograd.forward_ad.make_dual(a, t) for a, t in zip(args, d))
            return torch.autograd.forward_ad.unpack_dual(fn(*duals)).tangent
    for a, b in zip(torch.autograd.grad(tangent(native).sum(), args), torch.autograd.grad(tangent(reference).sum(), args)):
        close(a, b)
    for index in range(7):
        selected = tuple(a.detach().requires_grad_(i == index) for i, a in enumerate(args))
        close(torch.autograd.grad(native(*selected).sum(), selected[index])[0],
              torch.autograd.grad(reference(*selected).sum(), selected[index])[0])


def test_actual_native_primal_and_product_dispatch(monkeypatch):
    import importlib
    module = importlib.import_module('warpSPH.modules.adaptiveSupport.native.nt_update')
    extension = module.build()
    calls = []
    class Recording:
        def __getattr__(self, name):
            def invoke(*a, **k):
                calls.append(name)
                return getattr(extension, name)(*a, **k)
            return invoke
    monkeypatch.setattr(module, 'build', lambda: Recording())
    args = tuple(a.requires_grad_() for a in fields())
    torch.autograd.grad(native(*args).sum(), args)
    torch.func.jvp(native, args, tuple(torch.ones_like(a) for a in args))
    native(*tuple(a.detach() for a in args))
    update(args[0].detach(), args[1].detach(), args[2].detach(), args[3].detach(),
           2.8, args[4].detach(), args[5].detach())
    assert {'owen_support_update', 'owen_support_update_tensor', 'owen_support_vjp', 'owen_support_jvp'} <= set(calls)


def test_deterministic_shared_input_reductions():
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        args = tuple(a.requires_grad_() for a in fields())
        first = torch.autograd.grad(native(*args).sum(), args)
        second = torch.autograd.grad(native(*args).sum(), args)
        expected = torch.autograd.grad(reference(*args).sum(), args)
        for a, b, e in zip(first, second, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            close(a, e)
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize('target', [0., -2., float('inf'), float('-inf'), float('nan')])
def test_scalar_target_arithmetic_matches_reference(target):
    psi, h, k, v, lo, hi, _ = fields()
    close(update(psi, h, k, v, target, lo, hi), reference(psi, h, k, v, lo, hi, target))
