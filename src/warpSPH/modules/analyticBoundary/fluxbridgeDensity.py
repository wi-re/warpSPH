"""Bounded shared W/Laplacian consumers; Scene still owns the rigid frame.

Only a stationary single BoxRep under the native polygon policy is selected.
Component capture requires a warmed workspace and a deferred status collector. Live
shape controls and other provider/geometry policies retain the Scene route.
Errors on the selected route propagate without fallback.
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


def _workspace(provider, state, kernel, *, extended=False):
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
    compatible = (cache is None or not extended or not getattr(cache, 'stationary', False)
                  or (cache.step.evaluator.bundle == 'wcsph_extended'
                      and cache.step.evaluator.cover_mode == 'gradient'))
    if compatible and cache is not None and cache.key == key and cache.motion_key == motion_key:
        return cache.step if cache.stationary else None
    if state.positions.is_cuda and torch.cuda.is_current_stream_capturing():
        # Eligibility can require host reads and geometry preparation. Capture
        # only an already qualified cache hit; never compile or read motion here.
        return None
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
    if cache.step is None or (extended and (cache.step.evaluator.bundle != 'wcsph_extended'
                                                or cache.step.evaluator.cover_mode != 'gradient')):
        evaluator = PolygonEvaluator.box(rep.lo.detach().cpu().numpy(), rep.hi.detach().cpu().numpy(),
            solid=rep.solid, backend='native', device=str(state.positions.device),
            kernel=families[kernel], precision=str(dtype).removeprefix('torch.'), bundle='wcsph_extended' if extended else 'wcsph', laplacian_activity=True,
            cover_mode='gradient' if extended else 'area')
        # Every rectangle has four segments: 4N is an exact capacity bound.
        # No growth or retry inside an evaluation.
        cache.step = evaluator.simulation(len(state.positions), 4 * len(state.positions))
    cache.motion_key, cache.motion = motion_key, motion
    cache.stationary = True
    provider._fluxbridgeDensity = cache
    return cache.step


def _captureGuard(provider):
    """Freeze structural ownership, while allowing in-place query/support/pose updates."""
    body, = provider.bodies
    rep, = body.reps
    rb, = provider.rigidBodies
    sources = (rep.lo, rep.hi)
    geometry = tuple(_token(v) for v in sources)
    motion = (rb.linearVelocity, rb.angularVelocity)
    motion_key = tuple(_token(v) for v in motion)
    pose = (rb.centerOfMass, rb.orientation)
    solid = rep.solid
    def check():
        if (provider.backend != 'native' or provider.box_mode != 'polygon'
                or len(provider.bodies) != 1 or provider.bodies[0] is not body
                or len(body.reps) != 1 or body.reps[0] is not rep
                or body.periodic is not None or rep.solid != solid
                or len(provider.rigidBodies) != 1 or provider.rigidBodies[0] is not rb
                or rb.representation is not body or getattr(rb, 'dynamic', True)
                or tuple(_token(v) for v in (rep.lo, rep.hi)) != geometry
                or tuple(_token(v) for v in (rb.linearVelocity, rb.angularVelocity)) != motion_key
                or rb.centerOfMass is not pose[0] or rb.orientation is not pose[1]):
            raise RuntimeError('FluxBridge density capture scope changed; recreate the graph')
        # Retain every tokenized source to prevent Python id reuse after a
        # replacement. Pose values can change in place; their storage is fixed.
        return sources, motion
    return check


def _checkStatus(step, guard):
    from ...utils.stepDecisions import recordingStepDecisions, StepDecision
    decisions = recordingStepDecisions()
    if decisions is None:
        step.check_status()
        return
    # A workspace can be updated several times within one integrator step.
    # Own each status snapshot: a later successful stage must not erase a
    # failure before the accepted-step checkpoint consumes it.
    values = torch.stack((step.status[0].to(torch.int64), step.adjacency.offsets[-1]))
    def check(host):
        # The callback also owns the workspace for the graph's lifetime, even
        # if an eager evaluation installs a new geometry/count cache meanwhile.
        if guard is not None:
            guard()
        code, count = host
        if code == 3:
            raise OverflowError(f'adjacency needs {int(count)} pairs; capacity is {step.pair_capacity}; recreate workspace')
        if code:
            raise ValueError('finite positions, positive supports and solid indicators in [0,1] required')
        return False
    decisions.append(StepDecision(values, check, lambda host, system: None))


class _Density(torch.autograd.Function):
    @staticmethod
    def forward(ctx, step, positions, supports, controls, differentiating):
        sources, guard, allowed = controls
        extra = len(supports) * (5 * supports.element_size() + 2) + 16
        if differentiating and not hasattr(step, '_density_vjp_buffers'):
            extra += len(supports) * 3 * supports.element_size()
        if step.array_bytes + extra > MAX_BYTES:
            raise ValueError('FluxBridge wall density exceeds workspace/snapshot budget')
        step.update(positions.detach(), supports.detach())
        _checkStatus(step, guard)  # Check eagerly or before accepting the recorded step.
        result = step.aggregate[0].clone()
        if allowed is not None:result.masked_fill_(~allowed,0)
        if differentiating:
            # Density is pointwise. The existing VJP for unit loads supplies
            # its query/support Jacobian, used for both products without a new
            # integral or derivative implementation. Snapshot reusable buffers.
            derivative = step.density_vjp(torch.ones_like(supports))
            dx, dh = derivative.positions.clone(), derivative.supports.clone()
            if allowed is not None:
                dx.masked_fill_(~allowed[:,None],0);dh.masked_fill_(~allowed,0)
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


class _Moments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, step, positions, supports, controls, differentiating):
        sources, guard, allowed = controls
        extra = len(supports) * ((24 if differentiating else 6) * supports.element_size() + 2) + 16
        if differentiating and not hasattr(step, '_moment_buffers'):
            extra += (18 * step.pair_capacity + 48 * len(supports)) * supports.element_size()
        if step.array_bytes + extra > MAX_BYTES:
            raise ValueError('FluxBridge wall moments exceed workspace/snapshot budget')
        step.update(positions.detach(), supports.detach())
        _checkStatus(step, guard)
        result = step.aggregate[:6].clone()
        if allowed is not None:result.masked_fill_(~allowed[None],0)
        if differentiating:
            jac = step.moment_jacobian().clone()
            if allowed is not None:jac.masked_fill_(~allowed[None,:,None],0)
            saved = (positions, supports, jac, *sources)
            ctx.save_for_backward(*saved)
            ctx.save_for_forward(*saved)
        return result

    @staticmethod
    def backward(ctx, load):
        if torch.is_grad_enabled():
            raise NotImplementedError('FluxBridge wall moments support first-order AD only')
        _, _, jac, *_ = ctx.saved_tensors
        product = (load[:, :, None] * jac).sum(0)
        return None, product[:, :2], product[:, 2], None, None

    @staticmethod
    def jvp(ctx, ignored, positions, supports, ignored_controls, ignored_flag):
        x, h, jac, *_ = ctx.saved_tensors
        dx = torch.zeros_like(x) if positions is None else positions
        dh = torch.zeros_like(h) if supports is None else supports
        return (jac * torch.cat((dx, dh[:, None]), dim=1)[None]).sum(2)



class _Laplacian(torch.autograd.Function):
    @staticmethod
    def forward(ctx, step, positions, supports, controls, differentiating):
        sources, guard, allowed = controls
        n = len(supports)
        extra = n * (4 if differentiating else 1) * supports.element_size() + 10*n + 16
        if differentiating and not hasattr(step, '_laplacian_buffers'):
            extra += (3*step.pair_capacity + 13*n) * supports.element_size()
        if step.array_bytes + extra > MAX_BYTES:
            raise ValueError('FluxBridge wall Laplacian exceeds workspace/snapshot budget')
        step.update(positions.detach(), supports.detach())
        _checkStatus(step, guard)
        result = step.aggregate[6].clone()
        activity = step.laplacian_activity().clone()
        if allowed is not None:
            result.masked_fill_(~allowed,0);activity.masked_fill_(~allowed,0)
        ctx.mark_non_differentiable(activity)
        if differentiating:
            jac = step.laplacian_jacobian().clone()
            if allowed is not None:jac.masked_fill_(~allowed[:,None],0)
            saved = (positions, supports, jac, *sources)
            ctx.save_for_backward(*saved)
            ctx.save_for_forward(*saved)
        return result, activity

    @staticmethod
    def backward(ctx, load, ignored_activity):
        if torch.is_grad_enabled():
            raise NotImplementedError('FluxBridge wall Laplacian supports first-order AD only')
        _, _, jac, *_ = ctx.saved_tensors
        return None, load[:, None] * jac[:, :2], load * jac[:, 2], None, None

    @staticmethod
    def jvp(ctx, ignored, positions, supports, ignored_controls, ignored_flag):
        x, h, jac, *_ = ctx.saved_tensors
        dx = torch.zeros_like(x) if positions is None else positions
        dh = torch.zeros_like(h) if supports is None else supports
        return (jac[:, :2]*dx).sum(1) + jac[:, 2]*dh, None


class _WallChannels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, step, positions, supports, controls, differentiating):
        sources, guard, allowed = controls
        n = len(supports)
        extra = n*(44 if differentiating else 11)*supports.element_size() + 10*n + 16
        if differentiating:
            for attr, pairs, queries in (('_moment_buffers',18,48),('_laplacian_buffers',3,13),('_extra_buffers',12,34)):
                if not hasattr(step,attr):extra += (pairs*step.pair_capacity+queries*n)*supports.element_size()
        if step.array_bytes + extra > MAX_BYTES:
            raise ValueError('FluxBridge wall channels exceed workspace/snapshot budget')
        step.update(positions.detach(), supports.detach())
        _checkStatus(step, guard)
        result, activity = step.aggregate.clone(), step.laplacian_activity().clone()
        if allowed is not None:
            result.masked_fill_(~allowed[None],0);activity.masked_fill_(~allowed,0)
        ctx.mark_non_differentiable(activity)
        if differentiating:
            jac = torch.cat((step.moment_jacobian(),step.laplacian_jacobian()[None],step.extra_jacobian()))
            if allowed is not None:jac.masked_fill_(~allowed[None,:,None],0)
            saved = (positions,supports,jac,*sources)
            ctx.save_for_backward(*saved);ctx.save_for_forward(*saved)
        return result, activity

    @staticmethod
    def backward(ctx, load, ignored_activity):
        if torch.is_grad_enabled():
            raise NotImplementedError('FluxBridge wall channels support first-order AD only')
        _, _, jac, *_ = ctx.saved_tensors
        product = (load[:,:,None]*jac).sum(0)
        return None, product[:,:2], product[:,2], None, None

    @staticmethod
    def jvp(ctx, ignored, positions, supports, ignored_controls, ignored_flag):
        x, h, jac, *_ = ctx.saved_tensors
        dx = torch.zeros_like(x) if positions is None else positions
        dh = torch.zeros_like(h) if supports is None else supports
        return (jac*torch.cat((dx,dh[:,None]),dim=1)[None]).sum(2), None


def _selectedWorkspace(provider, state, kernel, support, *, extended=False):
    if support is None:
        return None
    if state.positions.is_cuda and torch.cuda.is_current_stream_capturing():
        from ...utils.stepDecisions import recordingStepDecisions
        from ...utils.cudaGraph import _OUTER_CAPTURE
        # Integrated rigid state can be rebound during a whole step. Keep its
        # existing Scene route until that ownership contract is qualified;
        # the new collected scope is component replay with fixed input storage.
        if recordingStepDecisions() is None or _OUTER_CAPTURE[0]:
            return None
    return _workspace(provider, state, kernel, extended=extended)


def _inputs(provider, state, step):
    dtype = step.evaluator.dtype
    kin = provider.scene.kinematics(state.positions.to(dtype), dtype=dtype)
    local = kin.local[0].contiguous()
    supports = state.supports.to(dtype).contiguous()
    rep = provider.bodies[0].reps[0]
    from ...utils.stepDecisions import recordingStepDecisions
    guard = _captureGuard(provider) if recordingStepDecisions() is not None else None
    # Scene's BoundaryToFluid request excludes boundary/ghost query rows.
    # Snapshot this discrete mask; do not alter the standalone geometry API.
    kinds = getattr(state,'kinds',None)
    allowed = None if kinds is None else kinds.to(device=local.device)==0
    return kin, local, supports, ((rep.lo, rep.hi), guard, allowed)


def densityIntegral(provider, state, kernel, support):
    """Owned W integral in the qualified box scope; otherwise retain Scene."""
    step = _selectedWorkspace(provider, state, kernel, support)
    if step is None:
        return None
    _, local, supports, controls = _inputs(provider, state, step)
    return _Density.apply(step, local, supports, controls, _live(local) or _live(supports))


def momentIntegrals(provider, state, kernel, support):
    """Owned unscaled per-body W moments, with live Scene frame transforms."""
    step = _selectedWorkspace(provider, state, kernel, support)
    if step is None:
        return None
    kin, local, supports, controls = _inputs(provider, state, step)
    values = _Moments.apply(step, local, supports, controls, _live(local) or _live(supports))
    return SimpleNamespace(out=_worldMoments(provider,values), adj=SimpleNamespace(_kinematics=kin))


def _worldMoments(provider, values):
    rotation = provider.bodies[0].pose.R.to(values)
    c, s = rotation[0, 0], rotation[1, 0]
    gx, gy = values[1:3]
    gradient = torch.stack((c * gx - s * gy, s * gx + c * gy), dim=-1)
    a, b, d = values[3:6]
    cc, ss, cs = c*c, s*s, c*s
    xx = cc*a - 2*cs*b + ss*d
    xy = cs*(a-d) + (cc-ss)*b
    yy = ss*a + 2*cs*b + cc*d
    covariance = torch.stack((torch.stack((xx, xy), -1), torch.stack((xy, yy), -1)), -2)
    return {'lam': values[0][None], 'G': gradient[None], 'Cov': covariance[None]}


def laplacianIntegral(provider, state, kernel, support):
    """Owned physical Laplacian and raw coverage activity; otherwise retain Scene.

    The library integral contains each query h^-2. Preserve the existing
    mirror closure's common-support normalization explicitly, including live
    per-query supports. Activity is guard metadata only, never a coefficient.
    """
    step = _selectedWorkspace(provider, state, kernel, support)
    if step is None:
        return None
    kin, local, supports, controls = _inputs(provider, state, step)
    value, activity = _Laplacian.apply(step, local, supports, controls, _live(local) or _live(supports))
    common_support = support.to(supports) if isinstance(support, torch.Tensor) else support
    value = value * (supports / common_support).square()
    return SimpleNamespace(out={'lap': value[None]}, _fluxbridgePhysicalLap=True,
                           _fluxbridgeLaplacianActivity=activity[None],
                           adj=SimpleNamespace(_kinematics=kin))



def wallIntegrals(provider, state, kernel, support):
    """One owned W/Laplacian/first-moment/cover snapshot for the wall stage.

    Projection-only requests keep the smaller wcsph workspace. An extended
    workspace can also satisfy later smaller requests without a downgrade.
    """
    step = _selectedWorkspace(provider,state,kernel,support,extended=True)
    if step is None:
        return None
    kin, local, supports, controls = _inputs(provider,state,step)
    values, activity = _WallChannels.apply(step,local,supports,controls,_live(local) or _live(supports))
    out = _worldMoments(provider,values)
    rotation = provider.bodies[0].pose.R.to(values)
    c, s = rotation[0,0], rotation[1,0]
    def rotate(a,b):return torch.stack((c*a-s*b,s*a+c*b),dim=-1)[None]
    out['m1'] = rotate(*values[7:9])
    # Explicit normalized-cone mode avoids an h^2 area intermediate followed
    # by h^-3 rescaling. The detector retains its existing common-H factor.
    out['cover'] = rotate(*values[9:11])
    common_support = support.to(supports) if isinstance(support,torch.Tensor) else support
    out['lap'] = (values[6]*(supports/common_support).square())[None]
    return SimpleNamespace(out=out,adj=SimpleNamespace(_kinematics=kin),
        _fluxbridgeW=True,_fluxbridgePhysicalLap=True,_fluxbridgeLaplacianActivity=activity[None])


def combineProfiles(integrals, profiles):
    """Attach explicit retained profiles/contact to an owned canonical snapshot.

    WallState consumers use W group zero for their supported moment queries.
    Preserve those meanings rather than exposing the retained profile's group
    zero (tensile) as if it were the scheme kernel.
    """
    integrals.out.update(profiles.out)
    integrals.cone_area = profiles.cone_area
    integrals.dir_extreme = profiles.dir_extreme
    def evaluate(outputs,a1=None):
        result={}
        for output in outputs:
            if output.group!=0:
                raise NotImplementedError('Canonical wall packet supports scheme-W moment requests only')
            key={'lam':'lam','g0':'G','cov':'Cov','m1':'m1'}.get(output.kind)
            if key is not None:
                result[output.name]=integrals.out[key]
            elif output.kind=='a1g1':
                cov=integrals.out['Cov']
                if a1 is None or a1.numel()!=cov.shape[0]*cov.shape[1]*2:
                    raise ValueError('a1 [B,N,2] is required')
                result[output.name]=torch.einsum('bna,bnaj->bnj',a1.to(cov).reshape(*cov.shape[:2],2),cov)
            else:
                raise NotImplementedError('Unported canonical wall contraction: '+output.kind)
        return result
    integrals.evaluate=evaluate
    return integrals
