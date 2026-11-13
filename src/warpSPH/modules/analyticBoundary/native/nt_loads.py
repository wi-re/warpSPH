"""First-order native pressure/load products, with ordinary input-dtype arithmetic."""
from dataclasses import dataclass
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import materialize_cotangent
from ....native._build import build


@dataclass(frozen=True)
class Options:
    dimension: int
    threads: int = 128
    particles_per_tile: int = 512
    tiled: bool = True


def product(options, values, bar=None, directions=(None,)*10, mask=0, mode=0):
    pack = lambda t: None if t is None else materialize_cotangent(t)
    return tuple(build().wall_load_products(list(values), pack(bar),
        [pack(t) for t in directions], mask, mode, options.dimension,
        options.threads, options.particles_per_tile, options.tiled))


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, options, *values):
        return product(options, values[:10], directions=values[10:], mode=2)[0]

    @staticmethod
    def backward(ctx, *bars):
        raise NotImplementedError('Native wall loads support first-order AD only')

    @staticmethod
    def jvp(ctx, *directions):
        raise NotImplementedError('Native wall loads support first-order AD only')


class _Loads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, options, *values):
        ctx.options = options
        ctx.mask = sum(1 << k for k, v in enumerate(values)
                       if v.is_floating_point() and ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*values)
        ctx.save_for_forward(*values)
        return product(options, values)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, bar):
        if bar is None:
            return (None,)*11
        if any(forward_ad.unpack_dual(t).tangent is not None
               for t in (*ctx.saved_tensors, bar)):
            raise NotImplementedError('Native wall load reverse supports first-order AD only')
        return None, *product(ctx.options, ctx.saved_tensors, bar, mask=ctx.mask, mode=1)

    @staticmethod
    def jvp(ctx, _options, *directions):
        return _Jvp.apply(ctx.options, *ctx.saved_tensors, *directions)


def apply(values, options):
    active = any(v.is_floating_point() and
                 ((torch.is_grad_enabled() and v.requires_grad) or
                  forward_ad.unpack_dual(v).tangent is not None) for v in values)
    return _Loads.apply(options, *values) if active else product(options, values)[0]
