"""First-order native wall continuity."""
from dataclasses import dataclass
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import materialize_cotangent
from ....native._build import build


@dataclass(frozen=True)
class Options:
    threads: int = 128


def product(options,values,bar=None,directions=(None,)*5,mask=0,mode=0):
    pack=lambda t:None if t is None else materialize_cotangent(t)
    return tuple(build().wall_continuity_products(list(values),pack(bar),
        [pack(t) for t in directions],mask,mode,options.threads))


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*values):return product(options,values[:5],directions=values[5:],mode=2)[0]
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Native wall continuity supports first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Native wall continuity supports first-order AD only')


class _Continuity(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*values):
        ctx.options=options;ctx.mask=sum(1<<k for k in range(4) if ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False);ctx.save_for_backward(*values);ctx.save_for_forward(*values)
        return product(options,values)[0]
    @staticmethod
    @once_differentiable
    def backward(ctx,bar):
        if bar is None:return (None,)*6
        if any(forward_ad.unpack_dual(t).tangent is not None for t in (*ctx.saved_tensors,bar)):
            raise NotImplementedError('Native wall continuity reverse supports first-order AD only')
        return None,*product(ctx.options,ctx.saved_tensors,bar,mask=ctx.mask,mode=1)
    @staticmethod
    def jvp(ctx,_options,*directions):return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def apply(values,threads):
    options=Options(threads)
    active=any((torch.is_grad_enabled() and t.requires_grad) or forward_ad.unpack_dual(t).tangent is not None for t in values[:4])
    return _Continuity.apply(options,*values) if active else product(options,values)[0]
