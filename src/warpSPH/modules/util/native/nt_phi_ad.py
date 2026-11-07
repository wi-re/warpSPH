"""First-order native mean-limiter products on fixed CSR topology.

The public Warp diagnostic does not register autograd. These products are
native extensions, checked against independent equations and taped Warp helpers.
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
    kernel: int
    support: int
    direction: int
    policy: int
    limiter: int
    row_start: int
    topology: object

    def args(self):return list(self.parameters),self.kernel,self.support,self.direction,self.policy,self.limiter,self.row_start


def contiguous(values):return [None if v is None else materialize_cotangent(v) for v in values]


def primal(options,flat):
    f=contiguous(flat);p,k,s,d,policy,limiter,row=options.args()
    return build().utility_rows(f[:17],f[17:],p,k,s,d,3,policy,limiter,row)[0]


def product(options,flat,bar,directions,mask,jvp):
    f=contiguous(flat)
    return tuple(build().mean_phi_product(f[:17],f[17:],*options.args(),None if bar is None else materialize_cotangent(bar),contiguous(directions),mask,jvp,torch.are_deterministic_algorithms_enabled()))


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*args):return product(options,args[:22],None,args[22:],0,True)[0]
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Mean-limiter products support first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Mean-limiter products support first-order AD only')


class _Phi(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*flat):
        ctx.options=options;ctx.token=options.topology.token()
        ctx.mask=sum(1<<k for k,v in enumerate(flat) if v is not None and v.is_floating_point() and ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False);ctx.save_for_backward(*flat);ctx.save_for_forward(*flat)
        return primal(options,flat)
    @staticmethod
    @once_differentiable
    def backward(ctx,bar):
        if ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before mean-limiter reverse')
        if any(v is not None and forward_ad.unpack_dual(v).tangent is not None for v in (*ctx.saved_tensors,bar)):raise NotImplementedError('Mean-limiter reverse supports first-order AD only')
        return None,*product(ctx.options,ctx.saved_tensors,bar,(None,)*22,ctx.mask,False)
    @staticmethod
    def jvp(ctx,_options,*directions):
        if ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before mean-limiter JVP')
        return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def apply(options,geometry,fields):
    flat=(*geometry,*fields)
    active=any(v is not None and v.is_floating_point() and ((torch.is_grad_enabled() and v.requires_grad) or forward_ad.unpack_dual(v).tangent is not None) for v in flat)
    return _Phi.apply(options,*flat) if active else primal(options,flat)
