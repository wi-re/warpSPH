"""MDBC's detached first reverse and native first-order directional product."""
from dataclasses import dataclass
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from warpSPHCore.native._inputs import materialize_cotangent
from ....native._build import build


@dataclass
class Options:
    normalization: float
    kernel: int
    support: int
    direction: int
    topology: object

    def args(self):return self.normalization,self.kernel,self.support,self.direction


def contiguous(values):
    return [None if v is None else materialize_cotangent(v) for v in values]


def primal(options,flat):
    f=contiguous(flat)
    return tuple(build().mdbc_rows(f[:17],f[17:],*options.args()))


def product(options,flat,counts,bar,directions,mask,jvp):
    f=contiguous(flat)
    return tuple(build().mdbc_product(f[:17],f[17:],*options.args(),counts,
        None if bar is None else materialize_cotangent(bar),contiguous(directions),mask,jvp,
        torch.are_deterministic_algorithms_enabled()))


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*args):
        return product(options,args[:30],args[30],None,args[31:],0,True)[0]

    @staticmethod
    def backward(ctx,*bars):
        raise NotImplementedError('MDBC products are first-order; Warp has no JVP registration')

    @staticmethod
    def jvp(ctx,*directions):
        raise NotImplementedError('MDBC products are first-order; Warp has no JVP registration')


class _Mdbc(torch.autograd.Function):
    @staticmethod
    def forward(ctx,options,*flat):
        ctx.options=options;ctx.token=options.topology.token()
        ctx.mask=sum(1<<k for k,v in enumerate(flat) if v is not None and v.is_floating_point() and ctx.needs_input_grad[k+1])
        result=primal(options,flat)
        ctx.set_materialize_grads(False);ctx.mark_non_differentiable(result[1])
        ctx.save_for_backward(*flat,result[1]);ctx.save_for_forward(*flat,result[1])
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx,bar,_counts):
        if ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before MDBC reverse')
        values=ctx.saved_tensors
        if any(v is not None and forward_ad.unpack_dual(v).tangent is not None for v in (*values,bar)):
            raise NotImplementedError('MDBC reverse is first-order, matching Warp')
        return None,*product(ctx.options,values[:30],values[30],bar,(None,)*30,ctx.mask,False)

    @staticmethod
    def jvp(ctx,_options,*directions):
        if ctx.options.topology.token()!=ctx.token:raise RuntimeError('CSR topology changed before MDBC JVP')
        return _Jvp.apply(ctx.options,*ctx.saved_tensors,*directions),None


def apply(options,inputs,fields):
    flat=(*inputs,*fields)
    active=any(v is not None and v.is_floating_point() and ((torch.is_grad_enabled() and v.requires_grad) or forward_ad.unpack_dual(v).tangent is not None) for v in flat)
    return _Mdbc.apply(options,*flat) if active else primal(options,flat)
