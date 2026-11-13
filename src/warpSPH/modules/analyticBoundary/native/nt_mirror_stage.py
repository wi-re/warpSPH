"""First-order native mirror stage with a nondifferentiable coverage status."""
from dataclasses import dataclass
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import materialize_cotangent
from ....native._build import build


@dataclass(frozen=True)
class Options:
    approach: bool
    threads: int


def continuous(k,B):return k<6 or 8<=k<8+B


def product(options,values,bars=(None,None),directions=None,indices=(),mode=0):
    pack=lambda t:None if t is None else materialize_cotangent(t)
    return tuple(build().mirror_stage_products(list(values),[pack(t) for t in bars],
        [pack(t) for t in ((None,)*len(values) if directions is None else directions)],
        list(indices),mode,options.approach,options.threads))


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,K,*values):return product(options,values[:K],directions=values[K:],mode=2)[:2]
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Native mirror stage supports first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Native mirror stage supports first-order AD only')


class _Mirror(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*values):
        B=values[1].shape[0];ctx.options=options
        ctx.indices=tuple(k for k in range(len(values)) if continuous(k,B) and ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False);ctx.save_for_backward(*values);ctx.save_for_forward(*values)
        total,parts,status=product(options,values);ctx.mark_non_differentiable(status)
        return total,parts,status
    @staticmethod
    @once_differentiable
    def backward(ctx,total,parts,_status):
        if total is None and parts is None:return (None,)*(1+len(ctx.saved_tensors))
        if any(forward_ad.unpack_dual(t).tangent is not None for t in (*ctx.saved_tensors,*[b for b in (total,parts) if b is not None])):
            raise NotImplementedError('Native mirror reverse supports first-order AD only')
        return None,*product(ctx.options,ctx.saved_tensors,(total,parts),indices=ctx.indices,mode=1)
    @staticmethod
    def jvp(ctx,_options,*directions):
        total,parts=_Jvp.apply(ctx.options,len(ctx.saved_tensors),*ctx.saved_tensors,*directions)
        return total,parts,None


def apply(values,approach,threads):
    options=Options(approach,threads);B=values[1].shape[0]
    active=any(continuous(k,B) and ((torch.is_grad_enabled() and t.requires_grad) or forward_ad.unpack_dual(t).tangent is not None) for k,t in enumerate(values))
    return _Mirror.apply(options,*values) if active else product(options,values)
