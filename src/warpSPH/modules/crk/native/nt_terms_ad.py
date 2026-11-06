"""Native CRK coefficient products and differentiable analytic product rules.

The reference's AD path is general Torch pinv algebra, including nonsymmetric
perturbations of symmetric moments. Native first-order products use the same
Moore-Penrose rule. Higher derivatives compose these rules and a native small
inverse primitive; they never call the Torch coefficient or pinv primal.
"""
import torch
from warpSPHCore.pinv.products import pinv_jvp,pinv_vjp
from ....native._build import build


def contiguous(values):
    return [v.contiguous() if v is not None else None for v in values]


class Batchable(torch.autograd.Function):
    @classmethod
    def vmap(cls,info,in_dims,*args):
        if info.batch_size==0:
            shapes=[v.shape if d is None else v.shape[:d]+v.shape[d+1:] for v,d in zip(args,in_dims)]
            if cls is Inverse:return args[0].new_empty((0,)+shapes[0]),0
            if cls is Vjp:out=tuple(v.new_empty((0,)+s) for v,s in zip(args[:6],shapes[:6]))
            else:
                n=shapes[0][0];dim=shapes[1][1]
                out=tuple(args[0].new_empty((0,)+s) for s in ((n,),(n,dim),(n,dim),(n,dim,dim)))
            # Retain empty-batch dependencies without reading any data.
            zero=sum(v.unsqueeze(0)[:0].sum() for v in args if v.is_floating_point())
            return tuple(v+zero.expand_as(v) for v in out),(0,)*len(out)
        result=[cls.apply(*(v if d is None else v.select(d,i) for v,d in zip(args,in_dims))) for i in range(info.batch_size)]
        if isinstance(result[0],tuple):return tuple(torch.stack(v) for v in zip(*result)),(0,)*len(result[0])
        return torch.stack(result),0


class Inverse(Batchable):
    @staticmethod
    def forward(matrix):return build().crk_terms_inverse(matrix.contiguous())
    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(inputs[0],output);ctx.save_for_forward(inputs[0],output)
    @staticmethod
    def backward(ctx,bar):return pinv_vjp(*ctx.saved_tensors,bar)
    @staticmethod
    def jvp(ctx,direction):return pinv_jvp(*ctx.saved_tensors,direction)


def safe_fields(fields,mask):
    eye=torch.eye(fields[2].shape[-1],device=fields[2].device,dtype=fields[2].dtype)
    replacements=(1.,0.,eye,0.,0.,0.)
    return tuple(torch.where(mask.reshape((-1,)+(1,)*(v.ndim-1)),r,v) for v,r in zip(fields,replacements))


def intermediates(fields,counts):
    mask=(counts<2)|(torch.linalg.det(fields[2]).abs()<1e-14)
    m0,m1,m2,dm0,dm1,dm2=safe_fields(fields,mask)
    inv=Inverse.apply(m2)
    v=(inv@m1.unsqueeze(-1)).squeeze(-1)
    projection=(m1*v).sum(-1);schur=m0-projection
    tolerance=32*torch.finfo(m0.dtype).eps*(m0.abs()+projection.abs())
    mask=mask|(~torch.isfinite(schur))|(schur<=tolerance)
    m0,m1,m2,dm0,dm1,dm2=safe_fields(fields,mask)
    eye=torch.eye(m2.shape[-1],device=m2.device,dtype=m2.dtype)
    inv=torch.where(mask[:,None,None],eye,inv)
    v=(inv@m1.unsqueeze(-1)).squeeze(-1)
    left=(inv.mT@m1.unsqueeze(-1)).squeeze(-1)
    a=1/torch.where(mask,1.,schur)
    f=dm0-2*(dm1@v.unsqueeze(-1)).squeeze(-1)+(left[:,None,:,None]*dm2*v[:,None,None,:]).sum((-1,-2))
    return mask,(m0,m1,m2,dm0,dm1,dm2),inv,v,left,a,f


def analytic_vjp(*args):
    fields,counts,bars=args[:6],args[6],args[7:]
    mask,(_,m1,m2,dm0,dm1,dm2),inv,v,left,a,f=intermediates(fields,counts)
    ba,bb,bga,bgb=bars
    bf=-a[:,None].square()*bga
    ba=ba-2*a*(bga*f).sum(-1)
    bv=-bb-2*(dm1*bf[:,:,None]).sum(1)+(left[:,None,:,None]*dm2*bf[:,:,None,None]).sum((1,2))
    bl=(dm2*v[:,None,None,:]*bf[:,:,None,None]).sum((1,3))
    gdm0=bf
    gdm1=-2*bf[:,:,None]*v[:,None,:]-(bgb@inv)
    gdm2=bf[:,:,None,None]*left[:,None,:,None]*v[:,None,None,:]+(bgb@inv).unsqueeze(-1)*v[:,None,None,:]
    gi=-(bgb.mT@dm1)+(bgb.mT@(dm2@v[:,None,:,None]).squeeze(-1))
    bv=bv+((bgb@inv).unsqueeze(-1)*dm2).sum((1,2))
    bs=-ba*a.square();gm0=bs;gm1=-bs[:,None]*v;bv=bv-bs[:,None]*m1
    gi=gi+bv[:,:,None]*m1[:,None,:]+m1[:,:,None]*bl[:,None,:]
    gm1=gm1+(inv.mT@bv.unsqueeze(-1)).squeeze(-1)+(inv@bl.unsqueeze(-1)).squeeze(-1)
    gm2=pinv_vjp(m2,inv,gi)
    gradients=(gm0,gm1,gm2,gdm0,gdm1,gdm2)
    return tuple(torch.where(mask.reshape((-1,)+(1,)*(g.ndim-1)),0.,g) for g in gradients)


def analytic_jvp(*args):
    fields,counts,directions=args[:6],args[6],args[7:]
    mask,(_,m1,m2,dm0,dm1,dm2),inv,v,left,a,f=intermediates(fields,counts)
    ds=tuple(torch.where(mask.reshape((-1,)+(1,)*(v.ndim-1)),0.,v) for v in directions)
    d0,d1,d2,dd0,dd1,dd2=ds
    di=pinv_jvp(m2,inv,d2)
    dv=(di@m1.unsqueeze(-1)+inv@d1.unsqueeze(-1)).squeeze(-1)
    dl=(di.mT@m1.unsqueeze(-1)+inv.mT@d1.unsqueeze(-1)).squeeze(-1)
    da=-a.square()*(d0-(d1*v+m1*dv).sum(-1))
    df=dd0-2*(dd1@v.unsqueeze(-1)).squeeze(-1)-2*(dm1@dv.unsqueeze(-1)).squeeze(-1)
    df=df+(dl[:,None,:,None]*dm2*v[:,None,None,:]).sum((-1,-2))+(left[:,None,:,None]*dd2*v[:,None,None,:]).sum((-1,-2))+(left[:,None,:,None]*dm2*dv[:,None,None,:]).sum((-1,-2))
    dga=-2*a[:,None]*da[:,None]*f-a[:,None].square()*df
    dgb=-(dm1@di.mT)-(dd1@inv.mT)
    dgb=dgb+((dm2@v[:,None,:,None]).squeeze(-1)@di.mT)+((dd2@v[:,None,:,None]).squeeze(-1)@inv.mT)+((dm2@dv[:,None,:,None]).squeeze(-1)@inv.mT)
    return tuple(torch.where(mask.reshape((-1,)+(1,)*(v.ndim-1)),0.,v) for v in (da,-dv,dga,dgb))


class Product(Batchable):
    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs);ctx.save_for_forward(*inputs);ctx.set_materialize_grads(False)
    @classmethod
    def rule_inputs(cls,ctx):
        args=ctx.saved_tensors
        slots=tuple(i for i,v in enumerate(args) if v.is_floating_point())
        def rule(*values):
            inputs=list(args)
            for k,v in zip(slots,values):inputs[k]=v
            return cls.rule(*inputs)
        return args,slots,rule,tuple(args[k] for k in slots)
    @classmethod
    def backward(cls,ctx,*bars):
        args,slots,rule,values=cls.rule_inputs(ctx)
        outputs,pullback=torch.func.vjp(rule,*values)
        bars=tuple(torch.zeros_like(o) if b is None else b for o,b in zip(outputs,bars))
        gradients=pullback(bars);result=[None]*len(args)
        for k,g in zip(slots,gradients):result[k]=g
        return tuple(result)
    @classmethod
    def jvp(cls,ctx,*directions):
        args,slots,rule,values=cls.rule_inputs(ctx)
        # Reverse transforms may supply expanded cotangents with zero strides.
        # make_dual writes tangent metadata and requires nonoverlapping storage.
        values=tuple(v.clone() for v in values)
        ds=tuple(torch.zeros_like(args[k]) if directions[k] is None else directions[k].clone() for k in slots)
        if torch._C._are_functorch_transforms_active():return torch.func.jvp(rule,values,ds)[1]
        return torch.autograd.functional.jvp(rule,values,ds,create_graph=torch.is_grad_enabled())[1]


class Vjp(Product):
    rule=staticmethod(analytic_vjp)
    @staticmethod
    def forward(*args):
        if any(torch._C._functorch.is_legacy_batchedtensor(v) for v in args):return analytic_vjp(*args)
        return tuple(build().crk_terms_product(contiguous(args[:7]),contiguous(args[7:]),False))


class Jvp(Product):
    rule=staticmethod(analytic_jvp)
    @staticmethod
    def forward(*args):
        if any(torch._C._functorch.is_legacy_batchedtensor(v) for v in args):return analytic_jvp(*args)
        return tuple(build().crk_terms_product(contiguous(args[:7]),contiguous(args[7:]),True))


class Terms(Batchable):
    @staticmethod
    def forward(*fields):return tuple(build().crk_terms(contiguous(fields)))
    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs);ctx.save_for_forward(*inputs);ctx.set_materialize_grads(False)
    @staticmethod
    def backward(ctx,*bars):
        f=ctx.saved_tensors;n,d=f[1].shape
        shapes=((n,),(n,d),(n,d),(n,d,d))
        bars=tuple(f[0].new_zeros(s) if b is None else b for b,s in zip(bars,shapes))
        # Legacy vmap does not install autograd history for a custom Function
        # called inside its transform. Keep the analytic rule in this backward
        # context so create_graph retains the batched product's higher graph.
        if any(torch._C._functorch.is_legacy_batchedtensor(b) for b in bars):
            return (*analytic_vjp(*f,*bars),None)
        return (*Vjp.apply(*f,*bars),None)
    @staticmethod
    def jvp(ctx,*directions):
        f=ctx.saved_tensors
        ds=tuple(torch.zeros_like(v) if d is None else d for v,d in zip(f[:6],directions[:6]))
        if any(torch._C._functorch.is_legacy_batchedtensor(d) for d in ds):return analytic_jvp(*f,*ds)
        return Jvp.apply(*f,*ds)


def apply(fields):
    active=torch._C._are_functorch_transforms_active() or any((torch.is_grad_enabled() and v.requires_grad) or torch.autograd.forward_ad.unpack_dual(v).tangent is not None for v in fields[:6])
    return Terms.apply(*fields) if active else tuple(build().crk_terms(contiguous(fields)))
