"""Bounded eager polygon density consumer; Scene still owns the rigid frame.

Only a stationary single BoxRep under the native polygon policy is selected.
Capture, live shape controls and other provider/geometry policies retain the
existing Scene route. Errors on the selected route propagate without fallback.
"""
from types import SimpleNamespace

import torch

from ...native import backend

MAX_BYTES = 2**30  # Match the public native workspace/snapshot budget.


def _live(value):
    return isinstance(value, torch.Tensor) and (
        value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None)


def _token(value):
    if isinstance(value, torch.Tensor):
        return (id(value), value._version, value.dtype, value.device, value.requires_grad)
    return value


def _workspace(provider, state, kernel):
    # Structural/custom providers must not acquire an optional dependency just
    # because they implement the density protocol. The exact type check below
    # remains authoritative for the one canonical class we actually ported.
    if backend() != 'native' or type(provider).__module__ != 'warpSPHBoundaries.fluxbridge.warpsph':
        return None
    from warpSPHBoundaries.fluxbridge import SceneBoundary, PolygonEvaluator
    from warpSPHBoundaries.scene import BoxRep
    from warpSPHBoundaries.native.backend import is_native
    from warpSPHCore import KernelFunctions
    if (not is_native()
            or state.positions.ndim != 2 or state.positions.shape[1] != 2
            or state.positions.dtype not in (torch.float32, torch.float64)
            or type(provider) is not SceneBoundary.provider_type()
            or provider.backend != 'native' or provider.box_mode != 'polygon'
            or len(provider.bodies) != 1 or len(provider.bodies[0].reps) != 1):
        return None
    body = provider.bodies[0]
    rep = body.reps[0]
    bodies = getattr(provider, 'rigidBodies', ())
    if (type(rep) is not BoxRep or body.periodic is not None
            or len(bodies) != 1 or bodies[0].representation is not body
            or getattr(bodies[0], 'dynamic', True)
            or _live(rep.lo) or _live(rep.hi)):
        return None
    families = {KernelFunctions.Wendland2: 'w2', KernelFunctions.Wendland4: 'w4'}
    if kernel not in families:
        return None  # Preserve the provider's own unsupported-kernel guard.
    rb = bodies[0]
    # The evaluator holds body-local geometry. Pose remains live in Scene's
    # transform, so replacing a static pose tensor must not recompile geometry.
    sources = (rep.lo, rep.hi)
    motion = (rb.linearVelocity, rb.angularVelocity)
    motion_key = tuple(_token(v) for v in motion)
    dtype = provider.compute_dtype(state)
    key = (id(body), id(rep), rep.solid, kernel, dtype, state.positions.device,
           len(state.positions), tuple(_token(v) for v in sources))
    cache = getattr(provider, '_fluxbridgeDensity', None)
    if cache is not None and cache.key == key and cache.motion_key == motion_key:
        return cache.step if cache.stationary else None
    if cache is None or cache.key != key:
        cache = SimpleNamespace(key=key, sources=sources, step=None)
    # Motion selects eligibility, not local geometry. Static integration can
    # replace zero-valued rate tensors every step; recheck them without rebuilding
    # the unchanged polygon. Retain keyed inputs for both positive/negative hits.
    if (_live(rb.linearVelocity) or _live(rb.angularVelocity)
            or bool((rb.linearVelocity != 0).any()) or bool(rb.angularVelocity != 0)):
        cache.motion_key, cache.motion = motion_key, motion
        cache.stationary = False
        provider._fluxbridgeDensity = cache
        return None
    if cache.step is None:
        evaluator = PolygonEvaluator.box(rep.lo.detach().cpu().numpy(), rep.hi.detach().cpu().numpy(),
            solid=rep.solid, backend='native', device=str(state.positions.device),
            kernel=families[kernel], precision=str(dtype).removeprefix('torch.'), bundle='lean')
        # Every rectangle has four segments: 4N is an exact capacity bound.
        # No growth or retry inside an evaluation.
        cache.step = evaluator.simulation(len(state.positions), 4 * len(state.positions))
    cache.motion_key, cache.motion = motion_key, motion
    cache.stationary = True
    provider._fluxbridgeDensity = cache
    return cache.step


class _Density(torch.autograd.Function):
    @staticmethod
    def forward(ctx, step, positions, supports, sources, differentiating):
        extra = len(supports) * 5 * supports.element_size()
        if differentiating and not hasattr(step, '_density_vjp_buffers'):
            extra += len(supports) * 3 * supports.element_size()
        if step.array_bytes + extra > MAX_BYTES:
            raise ValueError('FluxBridge wall density exceeds workspace/snapshot budget')
        step.update(positions.detach(), supports.detach())
        step.check()  # Eager consumer: never accept a zeroed failed workspace.
        result = step.aggregate[0].clone()
        if differentiating:
            # Density is pointwise. The existing VJP for unit loads supplies
            # its query/support Jacobian, used for both products without a new
            # integral or derivative implementation. Snapshot reusable buffers.
            derivative = step.density_vjp(torch.ones_like(supports))
            dx, dh = derivative.positions.clone(), derivative.supports.clone()
            saved = (positions, supports, dx, dh, *sources)
            ctx.save_for_backward(*saved)
            ctx.save_for_forward(*saved)
        return result

    @staticmethod
    def backward(ctx, load):
        if torch.is_grad_enabled():
            raise NotImplementedError('FluxBridge wall density supports first-order AD only')
        _, _, dx, dh, *_ = ctx.saved_tensors
        return None, load[:, None] * dx, load * dh, None, None

    @staticmethod
    def jvp(ctx, ignored, positions, supports, ignored_sources, ignored_flag):
        _, h, dx, dh, *_ = ctx.saved_tensors
        result = torch.zeros_like(h)
        if positions is not None:
            result = result + (positions * dx).sum(-1)
        if supports is not None:
            result = result + supports * dh
        return result


def densityIntegral(provider, state, kernel, support):
    """Owned per-query integral, or None outside the declared eager scope.

    Explicit host support comes from fixed-support scheme setup. Captured
    evaluations keep the existing checked Scene machinery until the new status
    buffer is integrated into an accepted-step graph checkpoint.
    """
    if support is None or (state.positions.is_cuda and torch.cuda.is_current_stream_capturing()):
        return None
    step = _workspace(provider, state, kernel)
    if step is None:
        return None
    dtype = step.evaluator.dtype
    local = provider.scene.kinematics(state.positions.to(dtype), dtype=dtype).local[0].contiguous()
    supports = state.supports.to(dtype).contiguous()
    rep = provider.bodies[0].reps[0]
    return _Density.apply(step, local, supports, (rep.lo, rep.hi), _live(local) or _live(supports))
