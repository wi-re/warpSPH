"""Fused Owen update with native first-order products and composable AD rules.

Search indices are discrete. Knot/value gradients are accumulated with Torch's
index_add, so shared-input reductions follow its deterministic-mode policy.
Higher-order and legacy autograd batched products differentiate/evaluate the
analytic rules below, never the primal reference implementation.
"""
import torch
from ....native._build import build


def _geometry(psi, h, knots, values, minimum, maximum, target):
    left = (torch.searchsorted(knots, psi.double(), right=True) - 1).clamp(0, knots.numel()-2)
    num, den = psi.double()-knots[left], knots[left+1]-knots[left]
    r = num/den
    alpha = r.clamp(0, 1)
    y0, y1 = values[left], values[left+1]
    nh = (y0*(1-alpha)+y1*alpha).to(psi.dtype).to(h.dtype)
    s = target/nh
    a = .4*(1+torch.where(s >= 1, s.pow(-3), s.square()))
    factor = 1-a+a*s
    return left, num, den, r, alpha, y0, y1, nh, s, a, factor, factor*h, minimum*.25, maximum*4


def _analytic_vjp(*args):
    psi, h, knots, values, minimum, maximum, target, bar = args
    left, num, den, r, alpha, y0, y1, nh, s, a, factor, raw, lower, upper = _geometry(*args[:7])
    zero = torch.zeros_like(bar)
    graw = torch.where((raw >= lower) & (raw <= upper), bar, zero)
    gmin = torch.where((raw < lower) & (lower < upper), bar, zero)*.25
    gmax = torch.where((raw > upper) | (upper < lower), bar, zero)*4
    gf = graw*h
    ga = -gf+gf*s
    grow = torch.where(s >= 1, ga*.4, zero)
    gshrink = torch.where(s >= 1, zero, ga*.4)
    gs = gf*a + grow*(-3*s.pow(-4)) + gshrink*(2*s)
    gn = (-(gs*(target/nh))/nh).to(psi.dtype).double()
    gr = torch.where((r >= 0) & (r <= 1), -gn*y0+gn*y1, torch.zeros_like(r))
    gnum, gden = gr/den, -(gr*(num/den))/den
    gknots = torch.zeros_like(knots).index_add(0, left, -gnum-gden).index_add(0, left+1, gden)
    gvalues = torch.zeros_like(values).index_add(0, left, gn*(1-alpha)).index_add(0, left+1, gn*alpha)
    return (gnum.to(psi.dtype), graw*factor, gknots, gvalues,
            gmin.sum().reshape_as(minimum), gmax.sum().reshape_as(maximum),
            (gs/nh).sum().reshape_as(target))


def _analytic_jvp(*args):
    fields, directions = args[:7], args[7:]
    psi, h, knots, values, minimum, maximum, target = fields
    dp, dh, dk, dv, dmin, dmax, dt = directions
    left, num, den, r, alpha, y0, y1, nh, s, a, factor, raw, lower, upper = _geometry(*fields)
    dr = ((dp.double()-dk[left])-(num/den)*(dk[left+1]-dk[left]))/den
    da = torch.where((r < 0) | (r > 1), torch.zeros_like(dr), dr)
    dn = (dv[left]*(1-alpha)-y0*da+dv[left+1]*alpha+y1*da).to(psi.dtype).to(h.dtype)
    ds = (dt-s*dn)/nh
    da = .4*torch.where(s >= 1, -3*s.pow(-4)*ds, 2*s*ds)
    draw = (-da+da*s+a*ds)*h+factor*dh
    # Tensor clamp's forward rule uses strict comparisons, unlike its VJP.
    return torch.where(lower > upper, dmax*4,
                       torch.where(raw < lower, dmin*.25,
                                   torch.where(raw > upper, dmax*4, draw)))


def _contiguous(items):
    return [None if t is None else t.contiguous() for t in items]


def _native_vjp(*args):
    # torch.autograd.grad(is_grads_batched=True) uses legacy vmap, which does
    # not invoke Function.vmap. Evaluate the explicit rule for that transform.
    if any(torch._C._functorch.is_legacy_batchedtensor(a) for a in args):
        return _analytic_vjp(*args)
    fields, bar = args[:7], args[7]
    rows, left = build().owen_support_vjp(_contiguous(fields), bar.contiguous())
    psi, h, knots, values, minimum, maximum, target = fields
    gknots = torch.zeros_like(knots).index_add(0, left, rows[:, 2]).index_add(0, left+1, rows[:, 3])
    gvalues = torch.zeros_like(values).index_add(0, left, rows[:, 4]).index_add(0, left+1, rows[:, 5])
    return (rows[:, 0].to(psi.dtype).contiguous(), rows[:, 1].to(h.dtype).contiguous(), gknots, gvalues,
            rows[:, 6].to(h.dtype).sum().reshape_as(minimum),
            rows[:, 7].to(h.dtype).sum().reshape_as(maximum),
            rows[:, 8].to(h.dtype).sum().reshape_as(target))


class _Batchable(torch.autograd.Function):
    @classmethod
    def vmap(cls, info, in_dims, *args):
        # Slice before entering opaque native kernels; no BatchedTensor data_ptr.
        if info.batch_size == 0:
            shapes = [a.shape if d is None else a.shape[:d]+a.shape[d+1:]
                      for a, d in zip(args, in_dims)]
            if cls is _Vjp:
                return tuple(a.new_empty((0,)+s) for a, s in zip(args[:7], shapes[:7])), (0,)*7
            return args[1].new_empty((0,)+shapes[1]), 0
        results = [cls.apply(*(a if d is None else a.select(d, i)
                               for a, d in zip(args, in_dims)))
                   for i in range(info.batch_size)]
        if isinstance(results[0], tuple):
            return tuple(torch.stack(x) for x in zip(*results)), (0,)*len(results[0])
        return torch.stack(results), 0


class _Product(_Batchable):
    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)
        ctx.set_materialize_grads(False)

    @classmethod
    def backward(cls, ctx, *bars):
        inputs = ctx.saved_tensors
        outputs, pullback = torch.func.vjp(cls.rule, *inputs)
        if isinstance(outputs, tuple):
            bars = tuple(torch.zeros_like(o) if b is None else b for b, o in zip(bars, outputs))
        else:
            bars = torch.zeros_like(outputs) if bars[0] is None else bars[0]
        return pullback(bars)

    @classmethod
    def jvp(cls, ctx, *directions):
        inputs = ctx.saved_tensors
        directions = tuple(torch.zeros_like(a) if d is None else d for a, d in zip(inputs, directions))
        if not torch._C._are_functorch_transforms_active():
            # Classic forward_ad already owns the dual level here. Its API
            # cannot nest levels; reverse-over-reverse differentiates the same
            # rule without opening another one (also preserves create_graph).
            return torch.autograd.functional.jvp(
                cls.rule, inputs, directions, create_graph=torch.is_grad_enabled())[1]
        return torch.func.jvp(cls.rule, inputs, directions)[1]


class _Vjp(_Product):
    rule = staticmethod(_analytic_vjp)
    forward = staticmethod(_native_vjp)


class _Jvp(_Product):
    rule = staticmethod(_analytic_jvp)

    @staticmethod
    def forward(*args):
        if any(torch._C._functorch.is_legacy_batchedtensor(a) for a in args):
            return _analytic_jvp(*args)
        return build().owen_support_jvp(_contiguous(args[:7]), _contiguous(args[7:]))


class _Update(_Batchable):
    @staticmethod
    def forward(*fields):
        return build().owen_support_update_tensor(_contiguous(fields))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, bar):
        if bar is None:
            return (None,)*7
        return _Vjp.apply(*ctx.saved_tensors, bar)

    @staticmethod
    def jvp(ctx, *directions):
        fields = ctx.saved_tensors
        directions = tuple(torch.zeros_like(f) if d is None else d for f, d in zip(fields, directions))
        return _Jvp.apply(*fields, *directions)


def update(psi, supports, knots, values, target, minimum, maximum):
    fields = (psi, supports, knots, values, minimum.reshape(1), maximum.reshape(1))
    # Keep the scalar-target inference route free of tensor uploads or AD setup.
    active = torch._C._are_functorch_transforms_active() or any(
        t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in fields)
    if not active and not isinstance(target, torch.Tensor):
        return build().owen_support_update(_contiguous(fields), float(target))
    target = torch.as_tensor(target, dtype=supports.dtype, device=supports.device).reshape(1)
    return _Update.apply(*fields, target)
