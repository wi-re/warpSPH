"""First-order native simplified Godunov force/work products.

Frozen neighbor metadata, detached ordinary reverse matching Warp, and native
classic-forward extension. Reconstruction and star solvers share primal algebra.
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


def primal(options,flat):
    f=contiguous(flat)
    return tuple(build().gsph_rows(f[:17],f[17:32],*options.args(),f[32:],options.width,options.radius))


def product(options,flat,bars,directions,mask,jvp,aliases=None):
    f=contiguous(flat)
    if aliases is None:aliases=[id(x) if x is not None else 0 for x in flat[:32]]
    return tuple(build().gsph_product(f[:17],f[17:32],*options.args(),f[32:],options.width,options.radius,contiguous(bars),contiguous(directions[:32]),mask,jvp,torch.are_deterministic_algorithms_enabled(),aliases))


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*args):
        size=32+options.grids
        return product(options,args[:size],(None,None),args[size:],0,True)
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Godunov products support first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Godunov products support first-order AD only')


class _Gsph(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*flat):
        ctx.aliases=[id(x) if x is not None else 0 for x in flat[:32]]
        ctx.options=options;ctx.token=options.topology.token() if options.topology else None
        ctx.mask=sum(1<<k for k,v in enumerate(flat[:32]) if v is not None and v.is_floating_point() and ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False);ctx.save_for_backward(*flat);ctx.save_for_forward(*flat)
        return primal(options,flat)
    @staticmethod
    @once_differentiable
    def backward(ctx,*bars):
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before Godunov reverse')
        if any(v is not None and forward_ad.unpack_dual(v).tangent is not None for v in (*ctx.saved_tensors,*bars)):raise NotImplementedError('Godunov reverse supports first-order AD only, matching Warp')
        return None,*product(ctx.options,ctx.saved_tensors,bars,(None,)*32,ctx.mask,False,ctx.aliases),*((None,)*ctx.options.grids)
    @staticmethod
    def jvp(ctx,_options,*directions):
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before Godunov JVP')
        return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def apply(options,geometry,fields,grid):
    flat=(*geometry,*fields,*grid)
    active=any(v is not None and v.is_floating_point() and ((torch.is_grad_enabled() and v.requires_grad) or forward_ad.unpack_dual(v).tangent is not None) for v in flat[:32])
    return _Gsph.apply(options,*flat) if active else primal(options,flat)
