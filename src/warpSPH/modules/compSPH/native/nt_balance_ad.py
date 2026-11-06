"""First-order native derivatives for expanded compatible-energy partitions."""
from dataclasses import dataclass
import torch
from ....native._build import build

N=32

@dataclass(frozen=True)
class Options:
    direction:int
    scheme:int


def contiguous(values):
    return [v.contiguous() if v is not None else None for v in values]


def primal(options,flat):
    f=contiguous(flat)
    return build().compatible_balance(f[:17],f[17:],options.direction,options.scheme)


def product(options,flat,bar,directions,mask,jvp):
    f=contiguous(flat)
    return tuple(build().compatible_balance_product(f[:17],f[17:],options.direction,options.scheme,
        None if bar is None else bar.contiguous(),contiguous(directions),mask,jvp,
        torch.are_deterministic_algorithms_enabled()))


class Batchable(torch.autograd.Function):
    @classmethod
    def vmap(cls,info,in_dims,*args):
        if info.batch_size==0:
            def shape(i):
                v,d=args[i],in_dims[i]
                return v.shape if d is None else v.shape[:d]+v.shape[d+1:]
            if cls is Vjp:
                values=tuple(args[k+2].new_empty((0,)+shape(k+2)) if args[1]&(1<<k) else None for k in range(N))
            else:
                value=args[1].new_empty((0,shape(13)[0]))
                if cls is Balance:
                    for v in args[1:]:
                        if isinstance(v,torch.Tensor) and v.is_floating_point():value=value+v.unsqueeze(0)[:0].sum().to(value).expand_as(value)
                values=(value,)
            return values,tuple(None if v is None else 0 for v in values)
        result=[cls.apply(*(v if d is None else v.select(d,i) for v,d in zip(args,in_dims))) for i in range(info.batch_size)]
        return tuple(None if c[0] is None else torch.stack(c) for c in zip(*result)),tuple(None if v is None else 0 for v in result[0])


class Vjp(Batchable):
    @staticmethod
    def forward(options,mask,*args):
        if any(v is not None and torch._C._functorch.is_legacy_batchedtensor(v) for v in args):
            raise NotImplementedError('Legacy batched partition AD is unsupported by the reference and native operator')
        return product(options,args[:N],args[N],(None,)*N,mask,False)
    @staticmethod
    def setup_context(ctx,inputs,output):pass
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Partition products are first-order, matching the Warp reverse contract')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Higher-order partition products are unsupported by the reference and native operator')


class Jvp(Batchable):
    @staticmethod
    def forward(options,*args):return product(options,args[:N],None,args[N:],0,True)
    @staticmethod
    def setup_context(ctx,inputs,output):pass
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Partition products are first-order, matching the Warp reverse contract')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Higher-order partition products are unsupported by the reference and native operator')


class Balance(Batchable):
    @staticmethod
    def forward(options,*flat):return (primal(options,flat),)
    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.options=inputs[0]
        ctx.mask=sum(1<<i for i,v in enumerate(inputs[1:]) if v is not None and v.is_floating_point() and ctx.needs_input_grad[i+1])
        ctx.save_for_backward(*inputs[1:]);ctx.save_for_forward(*inputs[1:]);ctx.set_materialize_grads(False)
    @staticmethod
    def backward(ctx,bar):
        saved=ctx.saved_tensors
        if any(v is not None and torch.autograd.forward_ad.unpack_dual(v).tangent is not None for v in (*saved,bar)):
            raise NotImplementedError('Higher-order partition products are unsupported by the reference and native operator')
        return (None,*Vjp.apply(ctx.options,ctx.mask,*saved,bar))
    @staticmethod
    def jvp(ctx,_options,*directions):return Jvp.apply(ctx.options,*ctx.saved_tensors,*directions)


def apply(options,geometry,fields):
    flat=(*geometry,*fields)
    active=torch._C._are_functorch_transforms_active() or any(v is not None and v.is_floating_point() and (
        (torch.is_grad_enabled() and v.requires_grad) or torch.autograd.forward_ad.unpack_dual(v).tangent is not None) for v in flat)
    return Balance.apply(options,*flat)[0] if active else primal(options,flat)
