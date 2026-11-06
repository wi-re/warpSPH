"""First-order native material-density VJP/JVP on fixed discrete topology.

The Warp reference reverse products are detached and its OperatorSpec has no
JVP. Native adds a joint JVP and modern batching. Higher products, legacy
batched reference AD and row-chunk AD remain inherited unsupported contracts.
"""
from dataclasses import dataclass
import torch
from ....native._build import build

N=23
SLOTS=(0,1,2,3,4,7,8,17,18,19,20)


@dataclass(frozen=True)
class Options:
    kernel:int
    policy:int


def contiguous(values):return [v.contiguous() if v is not None else None for v in values]


def with_topology(flat):
    if flat[10] is not None:return flat
    from types import SimpleNamespace
    from warpSPHCore import SupportScheme
    from warpSPHCore.radiusSearch.native.wrapper import radiusSearch
    # Resolve search inside Function.forward, after transform wrappers have
    # been removed. Each linearization owns its discrete CSR in input order.
    with torch.no_grad():
        q=SimpleNamespace(positions=flat[0].detach(),supports=flat[2].detach())
        r=SimpleNamespace(positions=flat[1].detach(),supports=flat[3].detach())
        domain=SimpleNamespace(min=flat[7].detach(),max=flat[8].detach(),periodic=flat[9],dim=flat[0].shape[1])
        a=radiusSearch(q,domain,r,SupportScheme.Scatter,backend='native')
    result=list(flat);result[10:13]=(a.edgeOffsets,a.numNeighbors,a.paddedJ)
    return tuple(result)


def primal(options,flat):
    f=contiguous(flat)
    return build().crk_material_density(f[:17],f[17:],options.kernel,options.policy)


def product(options,flat,bar,directions,mask,jvp):
    f=contiguous(flat)
    return tuple(build().crk_material_density_product(f[:17],f[17:],options.kernel,options.policy,
        None if bar is None else bar.contiguous(),contiguous(directions),mask,jvp,
        torch.are_deterministic_algorithms_enabled()))


class Batchable(torch.autograd.Function):
    @classmethod
    def vmap(cls,info,in_dims,*args):
        if info.batch_size==0:
            def shape(k):
                v,d=args[k],in_dims[k];return v.shape if d is None else v.shape[:d]+v.shape[d+1:]
            if cls is Vjp:
                out=tuple(args[k+2].new_empty((0,)+shape(k+2)) if args[1]&(1<<k) else None for k in range(N))
                return out,tuple(None if v is None else 0 for v in out)
            out=args[1].new_empty((0,shape(1)[0]))
            for v in args[1:]:
                if isinstance(v,torch.Tensor) and v.is_floating_point():out=out+v.unsqueeze(0)[:0].sum().expand_as(out)
            if cls is Jvp:return out,0
            n=shape(1)[0]
            offsets=args[11].new_empty((0,n)) if args[11] is not None else torch.empty((0,n),device=out.device,dtype=torch.int64)
            counts=torch.empty((0,n),device=out.device,dtype=torch.int32)
            neighbors=args[13].new_empty((0,shape(13)[0])) if args[13] is not None else torch.empty((0,0),device=out.device,dtype=torch.int64)
            return (out,offsets,counts,neighbors),(0,0,0,0)
        results=[cls.apply(*(v if d is None else v.select(d,i) for v,d in zip(args,in_dims))) for i in range(info.batch_size)]
        if not isinstance(results[0],tuple):return torch.stack(results),0
        columns=list(zip(*results))
        if cls is Density:
            size=max(v.numel() for v in columns[3])
            columns[3]=tuple(torch.nn.functional.pad(v,(0,size-v.numel()),value=-1) for v in columns[3])
        return tuple(None if c[0] is None else torch.stack(c) for c in columns),tuple(None if v is None else 0 for v in results[0])


class Vjp(Batchable):
    @staticmethod
    def forward(options,mask,*args):
        if any(v is not None and torch._C._functorch.is_legacy_batchedtensor(v) for v in args):
            raise NotImplementedError('Legacy batched material-density AD is unsupported by the reference and native operator')
        return product(options,args[:N],args[N],(None,)*N,mask,False)
    @staticmethod
    def setup_context(ctx,inputs,output):pass
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Material-density products are first-order, matching the Warp reverse contract')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Higher-order material-density products are unsupported by the reference and native operator')


class Jvp(Batchable):
    @staticmethod
    def forward(options,*args):return product(options,args[:N],None,args[N:],0,True)[0]
    @staticmethod
    def setup_context(ctx,inputs,output):pass
    @staticmethod
    def backward(ctx,*bars):raise NotImplementedError('Material-density products are first-order, matching the Warp reverse contract')
    @staticmethod
    def jvp(ctx,*directions):raise NotImplementedError('Higher-order material-density products are unsupported by the reference and native operator')


class Density(Batchable):
    @staticmethod
    def forward(options,*flat):
        f=with_topology(flat)
        return primal(options,f),*(v.view_as(v) for v in f[10:13])
    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.options=inputs[0];f=list(inputs[1:]);f[10:13]=output[1:]
        ctx.mask=sum(1<<k for k in SLOTS if ctx.needs_input_grad[k+1])
        ctx.save_for_backward(*f);ctx.save_for_forward(*f)
        ctx.mark_non_differentiable(*output[1:]);ctx.set_materialize_grads(False)
    @staticmethod
    def backward(ctx,bar,*_topology):
        f=ctx.saved_tensors
        if any(v is not None and torch.autograd.forward_ad.unpack_dual(v).tangent is not None for v in (*f,bar)):
            raise NotImplementedError('Higher-order material-density products are unsupported by the reference and native operator')
        if bar is None:return (None,)*(N+1)
        return (None,*Vjp.apply(ctx.options,ctx.mask,*f,bar))
    @staticmethod
    def jvp(ctx,_options,*directions):return Jvp.apply(ctx.options,*ctx.saved_tensors,*directions),None,None,None


def apply(options,geometry,fields):
    flat=(*geometry,*fields)
    active=torch._C._are_functorch_transforms_active() or any(v is not None and v.is_floating_point() and (
        (torch.is_grad_enabled() and v.requires_grad) or torch.autograd.forward_ad.unpack_dual(v).tangent is not None) for v in flat)
    return Density.apply(options,*flat)[0] if active else primal(options,with_topology(flat))
