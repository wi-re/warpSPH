"""Native first-order CompSPH direct compatible returned work rate."""
from dataclasses import dataclass
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import materialize_cotangent
from ....native._build import build
SLOTS=42


@dataclass
class Options:
    parameters: tuple
    flags: tuple
    kernel: int
    support: int
    direction: int
    row_start: int
    add: bool
    reduce: bool
    topology: object=None
    def args(self):return list(self.parameters),list(self.flags),self.kernel,self.support,self.direction,self.row_start,self.add,self.reduce


def contiguous(values):return [None if v is None else materialize_cotangent(v) for v in values]


def product(options,flat,bars,directions,mask,mode):
    # Preserve caller-owned work storage during the primal mutation.
    f=[v if mode==0 and k==39 else None if v is None else materialize_cotangent(v) for k,v in enumerate(flat)]
    return tuple(build().comp_work_products(f[:17],f[17:],*options.args(),contiguous(bars),contiguous(directions),mask,mode,torch.are_deterministic_algorithms_enabled()))


def primal(options,flat):return product(options,flat,(None,),(None,)*SLOTS,0,0)[0]


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*args):return product(options,args[:SLOTS],(None,),args[SLOTS:],0,2)[0]
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('CompSPH direct work products support first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('CompSPH direct work products support first-order AD only')


class _Work(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*flat):
        ctx.options=options;ctx.token=options.topology.token() if options.topology else None
        ctx.mask=sum(1<<k for k,v in enumerate(flat) if v is not None and v.is_floating_point() and ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False);ctx.save_for_backward(*flat);ctx.save_for_forward(*flat)
        return primal(options,flat)
    @staticmethod
    @once_differentiable
    def backward(ctx,bar):
        bars=(bar,)
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before CompSPH direct work reverse')
        if any(v is not None and forward_ad.unpack_dual(v).tangent is not None for v in (*ctx.saved_tensors,*bars)):raise NotImplementedError('CompSPH direct work reverse supports first-order AD only, matching Warp')
        return None,*product(ctx.options,ctx.saved_tensors,bars,(None,)*SLOTS,ctx.mask,1)
    @staticmethod
    def jvp(ctx,_options,*directions):
        if ctx.options.topology and ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before CompSPH direct work JVP')
        return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def apply(options,geometry,fields):
    flat=(*geometry,*fields)
    active=any(v is not None and v.is_floating_point() and ((torch.is_grad_enabled() and v.requires_grad) or forward_ad.unpack_dual(v).tangent is not None) for v in flat)
    return _Work.apply(options,*flat) if active else primal(options,flat)
