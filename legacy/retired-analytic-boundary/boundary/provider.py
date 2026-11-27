"""The boundary provider: a structural protocol and the adapter to the `warpSPHBoundaries` package.

The protocol is what the scheme consumes (it is defined here, in the scheme's own package; the boundary
package depends on warpSPHCore only and never imports warpSPH):

    bodies                                        the rigid bodies (pose, velocity, acceleration), bound to the integrated state
    aggregate(ps, support, kernel, laplacian, ...)  the wall integrals at the particles `ps`: `.out` (lam, G, Cov, cover, lap, tens),
                                                  `.evaluate(...)` for the hydrostatic term A(a1), `.cone_area(axis, halfAngle)`,
                                                  `.dir_extreme(vecs)` ([B, N]: the largest |cos| between a vector and a direction to a wall point in support: Michel's U_char)
    signed_distance(x, body, supportMax, want_body) (d, n, hit[, body index]) with d > 0 in the fluid

`buildBoundaryProvider` makes one from the analytic regions of a scene; `bindBodies` writes the integrated
`RigidBody` state (device tensors, updated in place by `integrateRigidBody`) into the provider's bodies at
the start of every right-hand-side evaluation, so a captured graph reads the live pose.
"""
from typing import Any, Protocol, Sequence

import torch

from ..configurations.region import RegionType

__all__ = ['BoundaryProvider', 'buildBoundaryProvider', 'bindBodies', 'periodicBox']


class BoundaryProvider(Protocol):
    bodies: Sequence[Any]

    def aggregate(self, ps: Any, support: float, kernel: Any = ..., laplacian: bool = False, fixedAdjacency: bool = True, lean: bool = False) -> Any: ...

    def signed_distance(self, x: torch.Tensor, body: Any = None, supportMax: float = None, want_body: bool = False) -> Any: ...


def periodicBox(domain):
    """The `warpSPHBoundaries` `Periodic` box of a warpSPH domain description (None without a periodic axis): the bounds and the per-axis flags (2D)."""
    flags = [bool(f) for f in domain.periodic.tolist()] if hasattr(domain.periodic, 'tolist') else [bool(f) for f in domain.periodic]
    if not any(flags):
        return None
    from warpSPHBoundaries.scene.periodic import Periodic
    lo, hi = [float(v) for v in domain.min.tolist()], [float(v) for v in domain.max.tolist()]
    return Periodic(tuple(lo[:2]), tuple(hi[:2]), tuple(flags[:2]))


def buildBoundaryProvider(regions, device, domain=None, support=None):
    """The provider of the analytic boundary regions (None when there are none): one scene holding the
    representations in region order. With a periodic `domain` (a periodic channel; passed only where the case sets `schemeConfig.analyticPeriodicWalls`: the sloshing / dam-break domains are periodic only as a hash-grid wrapper) every body sees the particles at the nearest image
    of its centre (`Scene.setPeriodic`; `support`: the largest kernel support, the reach of the images): a plate that spans the box
    is itself periodic."""
    reps = [r.representation for r in regions if r.type == RegionType.Boundary and getattr(r, 'representation', None) is not None]
    if not reps:
        return None
    from warpSPHBoundaries.fluxbridge import SceneBoundary
    from warpSPHBoundaries.scene import Scene
    for i, b in enumerate(reps):
        b.bodyId = i
    scene = Scene(reps, str(device))
    box = periodicBox(domain) if domain is not None else None
    if box is not None:
        if support is not None:
            box.checkSupport(float(support))
        scene.setPeriodic(box, float(support or 0.0))
    from ..native import backend
    from warpSPHBoundaries.native.backend import is_native
    # Boundary execution is independent of frontend operator dispatch. Preserve
    # the qualified polygon policy only for the fully native pair; mixed stacks
    # retain tables. Pass both choices explicitly: the bridge defaults differ.
    boundary_backend = 'native' if is_native() else 'warp'
    box_mode = 'polygon' if backend() == 'native' and boundary_backend == 'native' else 'table'
    return SceneBoundary(scene, backend=boundary_backend, box_mode=box_mode)


def bindBodies(provider, rigidBodies, dtype=torch.float64):
    """The integrated state of the analytic `RigidBody` objects into the provider's bodies (device tensors; the
    pose enters the kernels as (cos, sin) tensors, never as host floats, so this is capturable). The body
    objects of the provider are the `representation` of the RigidBody."""
    for rb in rigidBodies:
        b = getattr(rb, 'representation', None)
        if b is None:
            continue
        b.center = rb.centerOfMass.to(dtype)
        angle = torch.as_tensor(rb.orientation).to(dtype)
        b.angle, b._cs = angle, (torch.cos(angle), torch.sin(angle))
        b.linearVelocity = torch.as_tensor(rb.linearVelocity).to(dtype)
        b.angularVelocity = torch.as_tensor(rb.angularVelocity).to(dtype)
        b.linearAcceleration = torch.zeros_like(b.linearVelocity)
        b.angularAcceleration = torch.zeros_like(angle)
