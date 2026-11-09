"""Pointwise delta RHS assembly and final fluid masking.

Boundary update hooks run between these two operations. Captured forward kernels retain the Torch operation order. Eager execution
and reverse/JVP inputs use Torch, avoiding repeated native view conversion.
"""
import torch
from warpSPHCore._backend import BACKEND
if BACKEND == "warp":
    from ._warp_updates import wp, torchWarpStream, _native, _view, _assemble, _fluidMask


def assembleUpdate(state, pressure, forcing, gravity, dissipation, contact, continuity, diffusion):
    from ...systems.weaklyCompressible import WeaklyCompressibleSystemUpdate
    velocity = state.velocities
    from ...native import backend
    if backend() == 'native':
        from .native.nt_updates import update_fields
        dx,dv,drho,passive=update_fields((velocity,pressure,forcing,gravity,dissipation,contact,continuity,diffusion),0)
        return WeaklyCompressibleSystemUpdate(dxdt=dx,dvdt=dv,drhodt=drho,passive=passive,drhodt_kin=continuity)
    if not _native(velocity, pressure, forcing, gravity, dissipation, contact, continuity, diffusion):
        return WeaklyCompressibleSystemUpdate(dxdt=velocity.clone(),
            dvdt=pressure + forcing + gravity + dissipation + contact,
            drhodt=continuity + diffusion, passive=torch.zeros_like(continuity, dtype=torch.bool), drhodt_kin=continuity)
    dx, dv = torch.empty_like(velocity), torch.empty_like(velocity)
    drho = torch.empty_like(continuity)
    passive = torch.empty_like(continuity, dtype=torch.bool)
    with torchWarpStream(velocity.device):
        wp.launch(_assemble, dim=len(velocity), device=wp.device_from_torch(velocity.device),
            inputs=[_view(t) for t in (velocity, pressure, forcing, gravity, dissipation, contact,
                continuity, diffusion, dx, dv, drho, passive)])
    return WeaklyCompressibleSystemUpdate(dxdt=dx, dvdt=dv, drhodt=drho, passive=passive, drhodt_kin=continuity)


def maskFluidUpdate(update, kinds, keep=None):
    tensors = (update.dxdt, update.dvdt, update.drhodt, update.drhodt_kin)
    from ...native import backend
    if backend() == 'native':
        from .native.nt_updates import update_fields
        update.dxdt,update.dvdt,update.drhodt,update.drhodt_kin=update_fields(tensors,1,kinds,keep)
        return update
    if kinds.dtype != torch.int32 or not _native(*tensors, keep):
        if keep is not None:
            update.dvdt = update.dvdt * keep
        nonFluid = (kinds != 0).unsqueeze(-1)
        update.dxdt = torch.where(nonFluid, torch.zeros_like(update.dxdt), update.dxdt)
        update.dvdt = torch.where(nonFluid, torch.zeros_like(update.dvdt), update.dvdt)
        update.drhodt = torch.where(nonFluid.squeeze(-1), torch.zeros_like(update.drhodt), update.drhodt)
        update.drhodt_kin = torch.where(nonFluid.squeeze(-1), torch.zeros_like(update.drhodt_kin), update.drhodt_kin)
        return update
    outputs = tuple(torch.empty_like(t) for t in tensors)
    with torchWarpStream(update.dxdt.device):
        wp.launch(_fluidMask, dim=len(kinds), device=wp.device_from_torch(kinds.device),
            inputs=[_view(kinds), _view(keep), keep is not None, *map(_view, tensors), *map(_view, outputs)])
    update.dxdt, update.dvdt, update.drhodt, update.drhodt_kin = outputs
    return update
