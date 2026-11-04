"""Native pointwise meshless closure, retaining legacy/material floor policies."""
import torch
from warpSPHCore.native._checks import check_execution
from ....native._build import build


def _gamma(gamma,like):
    return gamma.to(like).reshape(-1).contiguous() if isinstance(gamma,torch.Tensor) else like.new_tensor([gamma])


def conserved(Q,volume,gamma,floor_pressure):
    g=_gamma(gamma,Q)
    check_execution(Q,volume,g)
    return tuple(build().meshless_primitives([Q.contiguous(),volume.contiguous(),g],Q.shape[1]-2,0,floor_pressure,0.,1.))


def diagnostics(volume,rho,pressure,gamma,nngb,dimension,ball):
    g=_gamma(gamma,rho)
    check_execution(volume,rho,pressure,g)
    return tuple(build().meshless_primitives([volume.contiguous(),rho.contiguous(),pressure.contiguous(),g],dimension,1,False,float(nngb),float(ball)))
