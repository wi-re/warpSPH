"""First-order native CRK products on supplied, fixed CSR topology.

The reference reverse products have no higher-order graph and its spec has no
JVP. Native implements both first-order products. Ancillary in-place work writes
are outside the scalar-return autograd contract, matching the reference wrapper.
"""
from dataclasses import dataclass
import torch
from ....native._build import build

N = 47


@dataclass(frozen=True)
class Options:
    parameters: tuple
    flags: tuple
    kernel: int
    direction: int
    mode: int
    row_start: int
    heating: bool
    retain: bool
    add: bool
    reduce: bool

    def args(self):
        return (list(self.parameters), list(self.flags), self.kernel, self.direction,
                self.mode, self.row_start, self.heating, self.retain, self.add, self.reduce)


def _contiguous(values):
    return [v.contiguous() if v is not None else None for v in values]


def _primal(options, flat):
    # The work buffer is caller-owned and must never be replaced by a copy.
    f = [v.contiguous() if v is not None and i != 44 else v for i, v in enumerate(flat)]
    return tuple(build().crk_force(f[:17], f[17:], *options.args()))


def _product(options, flat, bars, directions, mask, jvp):
    f = _contiguous(flat)
    return tuple(build().crk_force_product(f[:17], f[17:], *options.args(),
        _contiguous(bars), _contiguous(directions), mask, jvp,
        torch.are_deterministic_algorithms_enabled()))


class _Batchable(torch.autograd.Function):
    @classmethod
    def vmap(cls, info, in_dims, *args):
        if info.batch_size == 0:
            def shape(index):
                a, d = args[index], in_dims[index]
                return a.shape if d is None else a.shape[:d]+a.shape[d+1:]
            if cls is _Vjp:
                values = tuple(args[i+2].new_empty((0,)+shape(i+2)) if args[1] & (1 << i)
                               else None for i in range(N))
            else:
                options = args[0]
                n, dim = shape(1)
                pairs = shape(13)[0] if options.mode == 0 and options.retain else 1
                values = tuple(args[1].new_empty((0,)+s) for s in
                               ((n,dim),(pairs,dim),(pairs,dim),(n,)))
            if cls is _Force:
                # No slice is evaluated for an empty batch. Keep zero reverse
                # and forward connections to every floating input explicitly.
                for arg in args[1:]:
                    if isinstance(arg,torch.Tensor) and arg.is_floating_point():
                        zero=arg.unsqueeze(0)[:0].sum()
                        values=tuple(v+zero.to(v).expand_as(v) for v in values)
            return values, tuple(None if v is None else 0 for v in values)
        result = [cls.apply(*(a if d is None else a.select(d,i)
                              for a,d in zip(args,in_dims))) for i in range(info.batch_size)]
        return tuple(None if column[0] is None else torch.stack(column) for column in zip(*result)), tuple(
            None if v is None else 0 for v in result[0])


class _Vjp(_Batchable):
    @staticmethod
    def forward(options, mask, *args):
        if any(v is not None and torch._C._functorch.is_legacy_batchedtensor(v) for v in args):
            raise NotImplementedError('Legacy batched CRK AD is unsupported by the reference and native operator')
        return _product(options, args[:N], args[N:], (None,)*N, mask, False)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, *bars):
        raise NotImplementedError('CRK products are first-order, matching the Warp reverse contract')

    @staticmethod
    def jvp(ctx, *directions):
        raise NotImplementedError('Higher-order CRK products are unsupported by the reference and native operator')


class _Jvp(_Batchable):
    @staticmethod
    def forward(options, *args):
        return _product(options, args[:N], (None,)*4, args[N:], 0, True)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, *bars):
        raise NotImplementedError('CRK products are first-order, matching the Warp reverse contract')

    @staticmethod
    def jvp(ctx, *directions):
        raise NotImplementedError('Higher-order CRK products are unsupported by the reference and native operator')


class _Force(_Batchable):
    @staticmethod
    def forward(options, *flat):
        return _primal(options, flat)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.options = inputs[0]
        ctx.mask = sum(1 << i for i,v in enumerate(inputs[1:])
                       if v is not None and v.is_floating_point() and ctx.needs_input_grad[i+1])
        ctx.save_for_backward(*inputs[1:])
        ctx.save_for_forward(*inputs[1:])
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, *bars):
        saved = ctx.saved_tensors
        if any(v is not None and torch.autograd.forward_ad.unpack_dual(v).tangent is not None
               for v in (*saved,*bars)):
            raise NotImplementedError('Higher-order CRK products are unsupported by the reference and native operator')
        return (None,*_Vjp.apply(ctx.options,ctx.mask,*saved,*bars))

    @staticmethod
    def jvp(ctx, _options, *directions):
        return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def force(options, geometry, fields):
    flat = (*geometry,*fields)
    active = torch._C._are_functorch_transforms_active() or any(
        v is not None and v.is_floating_point() and (
            (torch.is_grad_enabled() and v.requires_grad) or
            torch.autograd.forward_ad.unpack_dual(v).tangent is not None) for v in flat)
    return _Force.apply(options,*flat) if active else _primal(options,flat)
