"""First-order native Inutsuka force/work products.

Frozen neighbor metadata, detached ordinary reverse matching Warp, and native
classic-forward extension. Convolved volume moments, interface reconstruction and star work share one pair trace.
"""
from dataclasses import dataclass
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import materialize_cotangent
from ....native._build import build


@dataclass
class Options:
    parameters: tuple
    flags: tuple
    kernel: int
    support: int
    direction: int
    row_start: int
    width: float
    radius: int
    grids: int
    topology: object = None

    def args(self):return list(self.parameters),list(self.flags),self.kernel,self.support,self.direction,self.row_start


def contiguous(values):return [None if v is None else materialize_cotangent(v) for v in values]


def product(options,flat,bars,directions,mask,mode,aliases=None):
    f=contiguous(flat)
    if aliases is None:
        first = {}
        aliases = [first.setdefault(id(v), k) if isinstance(v,torch.Tensor) else k for k,v in enumerate(flat[:32])]
    return tuple(build().inutsuka_density_products(f[:17],f[17:32],*options.args(),f[32:],options.width,options.radius,contiguous(bars),contiguous(directions[:32]),mask,mode,torch.are_deterministic_algorithms_enabled(),aliases))


def primal(options,flat):return product(options,flat,(None,None),(None,)*32,0,0)


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*args):
        size=32+options.grids
        return product(options,args[:size],(None,None),args[size:],0,2)
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Inutsuka force/work products support first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Inutsuka force/work products support first-order AD only')


class _Inutsuka(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*flat):
        ctx.options=options;ctx.token=options.topology.token() if options.topology else None
        first = {}
        ctx.aliases = [first.setdefault(id(v), k) if isinstance(v,torch.Tensor) else k for k,v in enumerate(flat[:32])]
        ctx.mask=sum(1<<k for k,v in enumerate(flat[:32]) if v is not None and v.is_floating_point() and ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False);ctx.save_for_backward(*flat);ctx.save_for_forward(*flat)
        return primal(options,flat)
    @staticmethod
    @once_differentiable
    def backward(ctx,*bars):
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before Inutsuka force/work reverse')
        if any(v is not None and forward_ad.unpack_dual(v).tangent is not None for v in (*ctx.saved_tensors,*bars)):raise NotImplementedError('Inutsuka force/work reverse supports first-order AD only, matching Warp')
        return None,*product(ctx.options,ctx.saved_tensors,bars,(None,)*32,ctx.mask,1,ctx.aliases),*((None,)*ctx.options.grids)
    @staticmethod
    def jvp(ctx,_options,*directions):
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before Inutsuka force/work JVP')
        return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def apply(options,geometry,fields,grid):
    flat=(*geometry,*fields,*grid)
    active=any(v is not None and v.is_floating_point() and ((torch.is_grad_enabled() and v.requires_grad) or forward_ad.unpack_dual(v).tangent is not None) for v in flat[:32])
    return _Inutsuka.apply(options,*flat) if active else primal(options,flat)
