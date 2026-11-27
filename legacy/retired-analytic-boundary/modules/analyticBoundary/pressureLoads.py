"""Pressure-wall reactions: readable Torch parity and a fused CUDA backend.

Inputs are G/A/V [B,N,D], P/surface/rho/m [N], x [N,D], centers [B,D]
and a prevalidated scalar squared pressure-clamp threshold. The live threshold
carries support/wall-mass derivatives. Surface membership is discrete.
"""
import torch


def _pressureAccelerationTorch(G, A, P, surface, rho, threshold):
    """Existing clamped hydrostatic wall law, evaluated in the supplied dtype."""
    pp = P.clamp_min(0)
    one = torch.ones_like(P)
    sign = torch.where((P >= 0) | (surface == 1), one, -one)
    q = (A*G).sum(-1) / G.square().sum(-1).clamp_min(threshold)
    if P.dtype == torch.float32:
        removed = torch.where(q < 0, (q+pp[None]).clamp_max(0), torch.zeros_like(q))
    else:
        theta = torch.where(q < 0, (pp[None]/(-q).clamp_min(1e-300)).clamp(0, 1), torch.ones_like(q))
        removed = (1-theta)*q
    effective = A-removed[..., None]*G
    return -((pp+sign*P)[None, :, None]*G+effective)/rho[None, :, None]


def pressureLoadsTorch(G, A, P, surface, rho, V, x, m, centers, threshold):
    """Reference delta-SPH pressure law and reaction moments in 2D or 3D."""
    acc = _pressureAccelerationTorch(G, A, P, surface, rho, threshold)
    lever = x[None]-centers[:, None]
    loads = []
    for a in (acc, V):
        force = -m[None, :, None]*a
        torque = ((lever[..., 0]*force[..., 1]-lever[..., 1]*force[..., 0])[..., None]
                  if x.shape[-1] == 2 else torch.linalg.cross(lever, force, dim=-1))
        loads.append(torch.cat((force.sum(1), torque.sum(1)), -1))
    return torch.stack(loads)


def pressureLoads(*values, backend='native', threads=128, particles_per_tile=512, tiled=True):
    """Explicit backend selection; native products are first-order CUDA FP32/64.

    Both backends return owned [2,B,3] (2D) or [2,B,6] (3D) reactions.
    Native never falls back after an AD, validation or launch error.
    """
    if backend == 'torch':
        return pressureLoadsTorch(*values)
    if backend != 'native':
        raise ValueError('pressureLoads backend must be native or torch')
    from .native.nt_loads import apply, Options
    return apply(values, Options(values[6].shape[-1], threads, particles_per_tile, tiled))
