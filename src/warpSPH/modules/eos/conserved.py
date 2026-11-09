"""Ideal-gas primitives from Q=(m,mv,E) and effective volume.

Native forward conversion is fused. Reverse/JVP inputs use Torch arithmetic.
Pressure uses raw specific energy; diagnostic energy retains its mass floor.
This helper does not select material laws. Explicit material callers can disable
the legacy pressure floor so negative thermal energy remains visible.
"""
import torch
import torch.autograd.forward_ad as fwAD
from warpSPHCore.type_config import get_torch_precision





def idealGasPrimitives(Q, volume, gamma, *, returnEnergy=False, floorPressure=True):
    from ...native import backend
    values=(Q,volume,*((gamma,) if isinstance(gamma,torch.Tensor) else ()))
    differentiable=any((torch.is_grad_enabled() and v.requires_grad) or fwAD.unpack_dual(v).tangent is not None for v in values)
    if backend()=='native' and not differentiable:
        from ..meshless.native.nt_primitives import conserved
        result=conserved(Q,volume,gamma,floorPressure)
        return result if returnEnergy else result[:3]
    if (not floorPressure or isinstance(gamma, torch.Tensor) or Q.dtype != get_torch_precision() or volume.dtype != Q.dtype
            or (torch.is_grad_enabled() and (Q.requires_grad or volume.requires_grad))
            or fwAD.unpack_dual(Q).tangent is not None or fwAD.unpack_dual(volume).tangent is not None):
        mass = Q[:, 0]
        rho = mass / volume
        vel = Q[:, 1:-1] / mass[:, None]
        kinetic = .5 * (vel * vel).sum(-1)
        rawEnergy = Q[:, -1] / mass - kinetic
        pressure = (gamma - 1.) * rho * rawEnergy
        if floorPressure:
            pressure = pressure.clamp_min(1.e-30)
        energy = Q[:, -1] / mass.clamp_min(1.e-30) - kinetic
        return (rho, vel, pressure, energy) if returnEnergy else (rho, vel, pressure)
    import warp as wp
    from warpSPHCore.type_config import scalar_t
    from warpSPHCore.autograd.stream import torchWarpStream
    from ._warp_conserved import _primitives
    n, dim = Q.shape[0], Q.shape[1] - 2
    rho, pressure, energy = (torch.empty(n, dtype=Q.dtype, device=Q.device) for _ in range(3))
    vel = torch.empty((n, dim), dtype=Q.dtype, device=Q.device)
    w = lambda t: wp.from_torch(t.detach(), dtype=scalar_t)
    with torchWarpStream(Q.device):
        wp.launch(_primitives, dim=n, device=wp.device_from_torch(Q.device),
            inputs=[w(Q), w(volume), scalar_t(gamma), w(rho), w(vel), w(pressure), w(energy)])
    return (rho, vel, pressure, energy) if returnEnergy else (rho, vel, pressure)



def __getattr__(name):
    if name != '_primitives':
        raise AttributeError(name)
    from ._warp_conserved import _primitives
    return _primitives
