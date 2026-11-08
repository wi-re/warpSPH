"""Sampling delta shift: spacing kernel, volume weighting and inherited reverse replay."""
from dataclasses import dataclass
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import materialize_cotangent
from ....native._build import build
SLOTS=25


@dataclass
class Options:
    kernel: int
    support: int
    direction: int
    R: float
    exponent: int
    rho0: float
    CFL: float
    Mach: float
    volume_weighted: bool
    normalization: float
    row_start: int
    width: float
    radius: int
    grids: int
    topology: object=None
    def args(self):return self.kernel,self.support,self.direction,self.R,self.exponent,self.rho0,self.CFL,self.Mach,self.volume_weighted,self.normalization,self.row_start


def contiguous(values):return [None if v is None else materialize_cotangent(v) for v in values]


def product(options,flat,bar,directions,mask,mode):
    f=contiguous(flat)
    return tuple(build().shifting_sample_products(f[:17],f[17:SLOTS],*options.args(),f[SLOTS:],options.width,options.radius,None if bar is None else materialize_cotangent(bar),contiguous(directions[:SLOTS]),mask,mode,torch.are_deterministic_algorithms_enabled()))


def primal(options,flat):return product(options,flat,None,(None,)*SLOTS,0,0)[0]


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*args):
        size=SLOTS+options.grids
        return product(options,args[:size],None,args[size:],0,2)[0]
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Sampling delta shift products support first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Sampling delta shift products support first-order AD only')


class _Sample(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*flat):
        ctx.options=options;ctx.token=options.topology.token() if options.topology else None
        ctx.mask=sum(1<<k for k,v in enumerate(flat[:SLOTS]) if v is not None and v.is_floating_point() and ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False);ctx.save_for_backward(*flat);ctx.save_for_forward(*flat)
        return primal(options,flat)
    @staticmethod
    @once_differentiable
    def backward(ctx,bar):
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before sampling delta shift reverse')
        if any(v is not None and forward_ad.unpack_dual(v).tangent is not None for v in (*ctx.saved_tensors,bar)):raise NotImplementedError('Sampling delta shift reverse is first-order, matching Warp')
        return None,*product(ctx.options,ctx.saved_tensors,bar,(None,)*SLOTS,ctx.mask,1),*((None,)*ctx.options.grids)
    @staticmethod
    def jvp(ctx,_options,*directions):
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before sampling delta shift JVP')
        return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def apply(options,geometry,fields,grid):
    flat=(*geometry,*fields,*grid)
    active=any(v is not None and v.is_floating_point() and ((torch.is_grad_enabled() and v.requires_grad) or forward_ad.unpack_dual(v).tangent is not None) for v in flat[:SLOTS])
    return _Sample.apply(options,*flat) if active else primal(options,flat)
