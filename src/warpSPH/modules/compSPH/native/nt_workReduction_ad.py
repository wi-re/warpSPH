"""Native work products with differentiable analytic rules for higher orders.

Unlike the Warp partition spec, the retained-work reference uses Torch when AD
is active. Its higher derivative contract is retained by differentiating these
product rules, without replaying its primal reduction.
"""
import torch
from ....native._build import build


def contiguous(values):return [v.contiguous() if v is not None else None for v in values]
def float_slots(flat):return (0,1,5) if flat[5] is not None else (0,1)


def parts(start,flat):
    velocity,work,counts,offsets,neighbors,entropy=flat
    # Expand only live CSR entries. Repeated/nonmonotone offsets and shared
    # edge addresses remain valid; unused capacity is never read.
    row=torch.repeat_interleave(torch.arange(counts.numel(),device=counts.device),counts.long())
    starts=counts.long().cumsum(0)-counts
    edges=offsets[row].long()+torch.arange(row.numel(),device=row.device)-starts[row]
    valid=torch.ones_like(row,dtype=torch.bool)
    i=row+start;j=neighbors[edges].long()
    delta=velocity[j]-velocity[i]
    weights=work[edges]
    dot=(delta*weights).sum(-1)
    if entropy is None:return row,i,j,edges,delta,weights,dot,torch.ones_like(dot),None,None
    si=torch.where(valid,entropy[i],0);sj=torch.where(valid,entropy[j],0)
    ai,aj=si.abs(),sj.abs();raw=ai+aj;den=raw.clamp_min(torch.finfo(velocity.dtype).tiny)
    num=torch.where(dot>0,aj,ai);fraction=num/den
    sign_i,sign_j=si.sign(),sj.sign()
    di=(torch.where(dot>0,0.,sign_i)-torch.where(raw>=torch.finfo(velocity.dtype).tiny,fraction*sign_i,0.))/den
    dj=(torch.where(dot>0,sign_j,0.)-torch.where(raw>=torch.finfo(velocity.dtype).tiny,fraction*sign_j,0.))/den
    active=(dot.abs()>1e-15)&((si-sj).abs()>1e-15)
    return row,i,j,edges,delta,weights,dot,torch.where(active,fraction,.5),torch.where(active,di,0.),torch.where(active,dj,0.)


def analytic_vjp(start,*args):
    flat,bar=args[:6],args[6];v,w,counts,_,_,entropy=flat
    if counts.numel()==0:
        zero=bar.sum()*0
        return tuple(torch.zeros_like(flat[k])+zero for k in float_slots(flat))
    row,i,j,edges,delta,weights,dot,f,di,dj=parts(start,flat)
    b=bar[row];bd=b*f
    pair=bd[:,None]*weights
    gv=torch.zeros_like(v).index_add(0,j,pair).index_add(0,i,-pair)
    gw=torch.zeros_like(w).index_add(0,edges,bd[:,None]*delta)
    if entropy is None:return gv,gw
    ge=torch.zeros_like(entropy).index_add(0,i,b*dot*di).index_add(0,j,b*dot*dj)
    return gv,gw,ge


def analytic_jvp(start,*args):
    flat=args[:6];v,w,counts,_,_,entropy=flat
    directions=args[6:];dv,dw=directions[:2]
    if counts.numel()==0:return v.new_zeros((0,))+sum(t.unsqueeze(0)[:0].sum() for t in directions)
    row,i,j,edges,delta,weights,dot,f,di,dj=parts(start,flat)
    ddelta=dv[j]-dv[i]
    dw=dw[edges]
    edge=f*((ddelta*weights+delta*dw).sum(-1))
    if entropy is not None:edge=edge+dot*(di*directions[2][i]+dj*directions[2][j])
    return v.new_zeros(counts.shape).index_add(0,row,edge)


def native_product(start,flat,bar,directions,mask,jvp):
    return tuple(build().compatible_work_reduce_product(contiguous(flat),start,
        None if bar is None else bar.contiguous(),contiguous(directions),mask,jvp,
        torch.are_deterministic_algorithms_enabled()))


class Batchable(torch.autograd.Function):
    @classmethod
    def vmap(cls,info,in_dims,*args):
        if info.batch_size==0:
            def shape(k):
                v,d=args[k],in_dims[k];return v.shape if d is None else v.shape[:d]+v.shape[d+1:]
            if cls is Vjp:
                values=tuple(args[k+1].new_empty((0,)+shape(k+1)) for k in float_slots(args[1:7]))
                return values,(0,)*len(values)
            out=args[1].new_empty((0,shape(3)[0]))
            for v in args[1:]:
                if isinstance(v,torch.Tensor) and v.is_floating_point():out=out+v.unsqueeze(0)[:0].sum().to(out).expand_as(out)
            return out,0
        result=[cls.apply(*(v if d is None else v.select(d,i) for v,d in zip(args,in_dims))) for i in range(info.batch_size)]
        if isinstance(result[0],tuple):return tuple(torch.stack(c) for c in zip(*result)),(0,)*len(result[0])
        return torch.stack(result),0


class Product(Batchable):
    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.start=inputs[0];ctx.save_for_backward(*inputs[1:]);ctx.save_for_forward(*inputs[1:]);ctx.set_materialize_grads(False)
    @classmethod
    def rule_inputs(cls,ctx):
        saved=ctx.saved_tensors
        slots=tuple(i for i,v in enumerate(saved) if v is not None and v.is_floating_point())
        def rule(*values):
            args=list(saved)
            for i,v in zip(slots,values):args[i]=v
            return cls.rule(ctx.start,*args)
        return saved,slots,rule,tuple(saved[k] for k in slots)
    @classmethod
    def backward(cls,ctx,*bars):
        saved,slots,rule,values=cls.rule_inputs(ctx)
        outputs,pullback=torch.func.vjp(rule,*values)
        seed=tuple(torch.zeros_like(v) if b is None else b for v,b in zip(outputs,bars)) if isinstance(outputs,tuple) else torch.zeros_like(outputs) if bars[0] is None else bars[0]
        gradients=pullback(seed);result=[None]*len(saved)
        for k,g in zip(slots,gradients):result[k]=g
        return (None,*result)
    @classmethod
    def jvp(cls,ctx,_start,*directions):
        saved,slots,rule,values=cls.rule_inputs(ctx)
        tangents=tuple(torch.zeros_like(saved[k]) if directions[k] is None else directions[k] for k in slots)
        if torch._C._are_functorch_transforms_active():return torch.func.jvp(rule,values,tangents)[1]
        return torch.autograd.functional.jvp(rule,values,tangents,create_graph=torch.is_grad_enabled())[1]


class Vjp(Product):
    rule=staticmethod(analytic_vjp)
    @staticmethod
    def forward(start,*args):
        if any(isinstance(v,torch.Tensor) and torch._C._functorch.is_legacy_batchedtensor(v) for v in args):return analytic_vjp(start,*args)
        flat=args[:6];slots=float_slots(flat)
        result=native_product(start,flat,args[6],(None,)*6,sum(1<<k for k in slots),False)
        return tuple(result[k] for k in slots)


class Jvp(Product):
    rule=staticmethod(analytic_jvp)
    @staticmethod
    def forward(start,*args):
        if any(isinstance(v,torch.Tensor) and torch._C._functorch.is_legacy_batchedtensor(v) for v in args):return analytic_jvp(start,*args)
        flat=args[:6];directions=[None]*6
        for k,d in zip(float_slots(flat),args[6:]):directions[k]=d
        return native_product(start,flat,None,directions,0,True)[0]


class Reduce(Batchable):
    @staticmethod
    def forward(start,*flat):return build().compatible_work_reduce(contiguous(flat),start)
    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.start=inputs[0];ctx.save_for_backward(*inputs[1:]);ctx.save_for_forward(*inputs[1:]);ctx.set_materialize_grads(False)
    @staticmethod
    def backward(ctx,bar):
        flat=ctx.saved_tensors
        if bar is None:return (None,)*7
        values=Vjp.apply(ctx.start,*flat,bar);result=[None]*6
        for k,v in zip(float_slots(flat),values):result[k]=v
        return (None,*result)
    @staticmethod
    def jvp(ctx,_start,*directions):
        flat=ctx.saved_tensors
        ds=tuple(torch.zeros_like(flat[k]) if directions[k] is None else directions[k] for k in float_slots(flat))
        return Jvp.apply(ctx.start,*flat,*ds)


def apply(flat,start):
    active=torch._C._are_functorch_transforms_active() or any(flat[k] is not None and (
        (torch.is_grad_enabled() and flat[k].requires_grad) or torch.autograd.forward_ad.unpack_dual(flat[k]).tangent is not None) for k in (0,1,5))
    return Reduce.apply(start,*flat) if active else build().compatible_work_reduce(contiguous(flat),start)
