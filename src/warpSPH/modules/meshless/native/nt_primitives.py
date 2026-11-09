"""Native pointwise meshless closure, retaining legacy/material floor policies."""
import torch
from warpSPHCore.native._checks import check_execution
from ....native._build import build


def _gamma(gamma,like):
    return gamma.to(like).reshape(-1).contiguous() if isinstance(gamma,torch.Tensor) else like.new_full((1,),gamma)


def conserved(Q,volume,gamma,floor_pressure):
    g=_gamma(gamma,Q)
    check_execution(Q,volume,g)
    return tuple(build().meshless_primitives([Q.contiguous(),volume.contiguous(),g],Q.shape[1]-2,0,floor_pressure,0.,1.))


def diagnostics(volume,rho,pressure,gamma,nngb,dimension,ball):
    g=_gamma(gamma,rho)
    from torch.autograd import forward_ad
    active=any((torch.is_grad_enabled() and v.requires_grad) or forward_ad.unpack_dual(v).tangent is not None
               for v in (volume,rho,pressure,g))
    if active:
        density=rho.clamp_min(1e-30)
        support=(float(nngb)*volume/float(ball))**(1./dimension)
        sound=(g*pressure/density).sqrt()
        entropy=pressure/density.pow(g)
        return support,sound,entropy
    check_execution(volume,rho,pressure,g)
    return tuple(build().meshless_primitives([volume.contiguous(),rho.contiguous(),pressure.contiguous(),g],dimension,1,False,float(nngb),float(ball)))
