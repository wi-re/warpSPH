"""C++ primal updates; preserve the shared Torch reverse/JVP equations."""
import torch
from ....native._build import build


def update_fields(fields,mode,kinds=None,keep=None):
    # These pointwise tensor equations already provide exact reverse/JVP rules.
    # They remain Torch for differentiable inputs; no Warp dispatch is involved.
    values=(*fields,keep)
    differentiable=any(v is not None and ((torch.is_grad_enabled() and v.requires_grad) or
        torch.autograd.forward_ad.unpack_dual(v).tangent is not None) for v in values)
    if differentiable:
        if mode==0:
            velocity,pressure,forcing,gravity,dissipation,contact,continuity,diffusion=fields
            return (velocity.clone(),pressure+forcing+gravity+dissipation+contact,
                    continuity+diffusion,torch.zeros_like(continuity,dtype=torch.bool))
        dx,dv,rho,kin=fields
        if keep is not None:dv=dv*keep
        nonfluid=kinds!=0
        return (torch.where(nonfluid[:,None],torch.zeros_like(dx),dx),
                torch.where(nonfluid[:,None],torch.zeros_like(dv),dv),
                torch.where(nonfluid,torch.zeros_like(rho),rho),
                torch.where(nonfluid,torch.zeros_like(kin),kin))
    fields=[v.contiguous() for v in fields]
    return build().delta_updates(fields,None if kinds is None else kinds.contiguous(),
                                None if keep is None else keep.contiguous(),mode)
