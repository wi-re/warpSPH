"""The mDBC no-penetration correction ('impulse' placement) for analytic walls.

A fluid particle at signed distance d < dx/4 from a wall that is closing on it (v_rel . n < 0, n into the fluid) gets
    v += - f vn n ,   f = 3 - 4 clip(1/2 + d / dx, 1/4, 1) ,
f = 1 at the face (inelastic), 2 for a particle dx/4 inside (reflection): the boundary-particle geometry of a flat wall
dx/2 inside the solid, as `computeMdbcNoPenShift` evaluates it on the boundary particles and their ghost nodes. v_rel = v - u_w
with u_w the velocity of the nearest wall at the contact point x - d n (a rigid body's field; 0 for BCType.zeros), so the law is
Galilean: a wall moving with the fluid does not act, the correction brings the RELATIVE normal velocity to (1 - f) vn.
"""
import torch

from ...utils.syncFree import deviceConstant
from ..gravity import computeGravity
from .wallTerms import _wallPinned, evaluateWall

__all__ = ['analyticNoPenShift']

F64 = torch.float64


def _normalImpulse(velocity, wallVelocity, distance, normal, near, covered, spacing):
    """Existing mDBC impulse on the selected active branch, in input precision."""
    vn = ((velocity - wallVelocity) * normal).sum(1)
    if velocity.dtype == torch.float32:
        # Python floating operands create FP64 zero tangents in forward AD.
        # Typed constants and spacing keep the complete selected-branch JVP
        # in FP32; fixed configuration scalars are cached outside capture.
        bias, slope, half, quarter, one = deviceConstant((3.,4.,.5,.25,1.), velocity.dtype, velocity.device).unbind()
        spacing = (spacing.to(velocity) if isinstance(spacing, torch.Tensor) else
                   deviceConstant((spacing,), velocity.dtype, velocity.device)[0])
        f = bias - slope * torch.clamp(half + distance / spacing, min=quarter, max=one)
        close = distance < quarter * spacing
    else:
        f = 3.0 - 4.0 * (0.5 + distance / spacing).clamp(0.25, 1.0)
        close = distance < 0.25 * spacing
    act = near & covered & close & (vn < 0)
    return torch.where(act[:, None], (-f * vn)[:, None] * normal, torch.zeros_like(normal))


def analyticNoPenShift(provider, state, config, schemeConfig, dx):
    """The velocity correction [N, 2] (state dtype), zero where the law does not act."""
    wall = evaluateWall(provider, state, config, schemeConfig, computeGravity(state, config, schemeConfig, None), profiles=())
    dtype = provider.compute_dtype(state) if hasattr(provider, 'compute_dtype') else F64
    x, v = state.positions.to(dtype), state.velocities.to(dtype)
    # Only the qualified native nonperiodic box route requests FP32 here.
    # Other representations/periodicity/table mode retain the Scene contract.
    distanceProvider = provider if dtype == torch.float32 else provider.scene
    d, n, hit, bidx = distanceProvider.signed_distance(x, supportMax=wall.support, want_body=True)
    pinned = _wallPinned(provider)
    # Fuse only the already-qualified native, nonperiodic planar owner. Wider
    # live body controls retain the existing Torch promotion contract.
    from ...native import backend
    from warpSPHBoundaries.native.backend import is_native
    bodies = provider.scene.bodies
    same = lambda t: isinstance(t, torch.Tensor) and t.dtype == dtype and t.device == x.device
    fused = (backend() == 'native' and is_native() and x.is_cuda
             and dtype in (torch.float32, torch.float64)
             and x.shape[1] == 2 and len(bodies) > 0
             and all(b.periodic is None and same(b.center) and same(b.linearVelocity)
                     and (same(b.angularVelocity) if isinstance(b.angularVelocity, torch.Tensor) else True)
                     for b in bodies)
             and (same(dx) if isinstance(dx, torch.Tensor) else True))
    if fused:
        from .contactImpulse import contactImpulse
        centers = torch.stack([b.center for b in bodies])
        velocity = torch.stack([b.linearVelocity for b in bodies])
        omega = torch.stack([b.angularVelocity.reshape(()) if isinstance(b.angularVelocity, torch.Tensor)
                             else deviceConstant((b.angularVelocity,), dtype, x.device)[0] for b in bodies])
        spacing = dx if isinstance(dx, torch.Tensor) else deviceConstant((dx,), dtype, x.device)[0]
        fixed = deviceConstant(tuple(pinned), torch.bool, x.device)
        return contactImpulse(x, v, d, n, centers, velocity, omega, spacing,
                              wall.lam.sum(0) > 1e-9, hit, bidx, fixed).to(state.velocities.dtype)
    cp = x - d[:, None] * n
    W = torch.stack([torch.zeros_like(cp) if pinned[bi] else b.velocityAt(cp) for bi, b in enumerate(provider.scene.bodies)])      # [B, N, 2]
    uw = W[bidx.clamp(min=0), torch.arange(len(x), device=x.device)]
    uw = torch.where((bidx >= 0)[:, None], uw, torch.zeros_like(uw))
    return _normalImpulse(v, uw, d, n, wall.lam.sum(0) > 1e-9, hit, dx).to(state.velocities.dtype)
