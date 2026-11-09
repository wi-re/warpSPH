"""Conserved-to-primitive conversion and diagnostic refresh without Torch op chains.

Native AD reuses the shared pointwise Torch products. The separate pressure and diagnostic
mass floors retain the reference's behavior even below the mass floor.
"""
import math
import torch
from warpSPHCore.mfm.backend import _forwardOnly
from ..eos.conserved import idealGasPrimitives

BALL = {1: 2.0, 2: math.pi, 3: 4.0 * math.pi / 3.0}




def primitives(Q, volume, gamma, *, returnEnergy=False):
    from ...native import backend
    if backend() != 'native':
        _forwardOnly(Q, volume, gamma if isinstance(gamma, torch.Tensor) else None)
    return idealGasPrimitives(Q, volume, gamma, returnEnergy=returnEnergy,
                              floorPressure=not isinstance(gamma, torch.Tensor))


def refreshPrimitives(state, geom, gamma, nngb, dim, *, updateSupports=True):
    rho, vel, pressure, energy = primitives(state.Q, geom.volume, gamma, returnEnergy=True)
    gammas = gamma.contiguous() if isinstance(gamma, torch.Tensor) else torch.full_like(rho, gamma)
    from ...native import backend
    if backend()=='native':
        from .native.nt_primitives import diagnostics
        support,sound,entropy=diagnostics(geom.volume,rho,pressure,gammas,nngb,dim,BALL[dim])
    else:
        import warp as wp
        from warpSPHCore import scalar_t
        from warpSPHCore.autograd.stream import torchWarpStream
        from ._warp_primitives import _diagnostics
        support, sound, entropy = (torch.empty_like(rho) for _ in range(3))
        w = lambda t: wp.from_torch(t.detach(), dtype=scalar_t)
        with torchWarpStream(rho.device):
            wp.launch(_diagnostics, dim=len(rho), device=wp.device_from_torch(rho.device),
                inputs=[w(geom.volume), w(rho), w(pressure), w(gammas), scalar_t(nngb), scalar_t(BALL[dim]),
                        scalar_t(1. / dim), w(support), w(sound), w(entropy)])
    if updateSupports:
        state.supports = support
    state.soundspeeds, state.entropies = sound, entropy
    state.densities, state.velocities, state.pressures = rho, vel, pressure
    state.masses, state.totalEnergies = state.Q[:, 0], state.Q[:, -1]
    state.internalEnergies = energy
    return rho, vel, pressure, energy


def particleGamma(state, schemeConfig):
    """Scalar gamma for legacy gases, or each pure particle's material gamma."""
    if getattr(schemeConfig, 'materials', None) is None:
        return float(schemeConfig.gamma)
    from ..eos.materials import materialRuntime
    runtime = materialRuntime(schemeConfig, state.Q[:, 0])
    return runtime.gammas[state.materials.long()]


def __getattr__(name):
    if name != '_diagnostics':
        raise AttributeError(name)
    from ._warp_primitives import _diagnostics
    return _diagnostics
