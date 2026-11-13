"""Bounded shared W/Laplacian consumers; Scene still owns the rigid frame.

Up to 64 stationary box/qualified convex surface bodies are selected.
Component capture requires a warmed workspace and a deferred status collector. Live
shape controls and other provider/geometry policies retain the Scene route.
Errors on the selected route propagate without fallback.
"""
from types import SimpleNamespace

import torch

from ...native import backend

MAX_BYTES = 2**30  # Match the public native workspace/snapshot budget.
MAX_BODIES = 64  # Qualify one complete portable mirror-stage descriptor group.


def _live(value):
    return isinstance(value, torch.Tensor) and (
        value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None)


def _token(value):
    if isinstance(value, torch.Tensor):
        return (id(value), value._version, value.dtype, value.device, value.requires_grad)
    return value


def _geometrySources(rep):
    return (rep.vertices, rep.edges) if rep.kind == 'surface' else (rep.lo, rep.hi)


def _geometryPolicy(rep):
    return ('surface', rep.background) if rep.kind == 'surface' else ('box', rep.solid)


def _surfaceLoop(rep):
    """Static eligibility/data lowering, not a new integration algorithm.

    A single strict convex directed loop (4..64 vertices), with solid on its
    existing left side. Do not repair/reorient arbitrary surface input, flatten
    holes, or remove a conditioned triangle method. Other surfaces retain Scene.
    """
    import numpy as np
    if (rep._triangle is not None or rep.background not in (0, 1)
            or rep.vertices.ndim != 2 or rep.vertices.shape[1] != 2
            or not 4 <= len(rep.vertices) <= 64 or rep.edges.shape != (len(rep.vertices), 2)):
        return None
    points = rep.vertices.detach().cpu().numpy()
    edges = rep.edges.detach().cpu().tolist()
    count = len(points)
    if not np.isfinite(points).all():return None
    if ({a for a,b in edges} != set(range(count)) or {b for a,b in edges} != set(range(count))):return None
    following = dict(edges)
    order, current = [], 0
    for _ in range(count):
        if current in order:return None
        order.append(current);current = following[current]
    if current != 0:return None  # Multiple loops/holes are a separate contract.
    points = points[order]
    wide = points.astype(np.longdouble)
    if np.max(np.abs(wide-wide[0])) > 1e37:return None
    delta = np.roll(wide, -1, axis=0)-wide
    offset = wide[None]-wide[:,None]
    cross = delta[:,0,None]*offset[:,:,1]-delta[:,1,None]*offset[:,:,0]
    mask = np.ones((count,count),dtype=bool)
    mask[np.arange(count),np.arange(count)] = False
    mask[np.arange(count),(np.arange(count)+1)%count] = False
    # Strict supporting half-planes prove convex/simple ordering and preserve
    # the existing winding/background convention. Collinear/concave/unordered
    # shapes are unqualified, not silently replaced by a different solid.
    if not np.all((1 if rep.background == 0 else -1)*cross[mask] > 0):return None
    return points


def _workspace(provider, state, kernel, *, extended=False):
    # Structural/custom providers must not acquire an optional dependency just
    # because they implement the protocol. Only the exact canonical class is ported.
    if backend() != 'native' or type(provider).__module__ != 'warpSPHBoundaries.fluxbridge.warpsph':
        return None
    from warpSPHBoundaries.fluxbridge import SceneBoundary, PolygonEvaluator
    from warpSPHBoundaries.scene import BoxRep, SurfaceRep
    from warpSPHBoundaries.native.backend import is_native
    from warpSPHCore import KernelFunctions
    bodies = provider.bodies
    rigid = getattr(provider, 'rigidBodies', ())
    if (not is_native()
            or state.positions.ndim != 2 or state.positions.shape[1] != 2
            or state.positions.dtype not in (torch.float32, torch.float64)
            or type(provider) is not SceneBoundary.provider_type()
            or provider.backend != 'native' or provider.box_mode != 'polygon'
            or not 1 <= len(bodies) <= MAX_BODIES or len(rigid) != len(bodies)):
        return None
    # Preserve Scene/body/load order. A mixed or partially eligible stack keeps
    # its complete existing route; never reorder bodies or split a provider.
    for body, rb in zip(bodies, rigid):
        if (len(body.reps) != 1 or type(body.reps[0]) not in (BoxRep, SurfaceRep)
                or body.periodic is not None or rb.representation is not body
                or getattr(rb, 'dynamic', True)
                or any(_live(v) for v in _geometrySources(body.reps[0]))
                or (type(body.reps[0]) is SurfaceRep and body.reps[0]._triangle is not None)):
            return None
    families = {KernelFunctions.Wendland2: 'w2', KernelFunctions.Wendland4: 'w4'}
    if kernel not in families:
        return None
    sources = tuple(v for b in bodies for v in _geometrySources(b.reps[0]))
    motion = tuple(v for rb in rigid for v in (rb.linearVelocity, rb.angularVelocity))
    motion_key = tuple(_token(v) for v in motion)
    dtype = provider.compute_dtype(state)
    # Frame/output dtype alone is not the arithmetic policy. SurfaceRep (and
    # wider box queries under an FP32 process) can retain FP64 topology/storage
    # with FP32 edge arithmetic. Compact FP32 polygons quantize topology too:
    # preserve the old route until that separate contract is represented.
    if provider.execution_dtype != dtype:return None
    common = (kernel, dtype, state.positions.device, len(state.positions))
    geometry = tuple((id(b), id(b.reps[0]), _geometryPolicy(b.reps[0]),
                      *(_token(v) for v in _geometrySources(b.reps[0]))) for b in bodies)
    key = (common, geometry)
    cache = getattr(provider, '_fluxbridgeDensity', None)
    def compatible(step):
        return not extended or (step.evaluator.bundle == 'wcsph_extended'
                               and step.evaluator.cover_mode == 'gradient')
    if (cache is not None and cache.key == key and cache.motion_key == motion_key
            and (not cache.stationary or all(compatible(step) for step in cache.steps))):
        return cache.steps if cache.stationary else None
    if state.positions.is_cuda and torch.cuda.is_current_stream_capturing():
        # Eligibility/preparation can read the host: only warmed cache hits capture.
        return None
    previous = cache
    if cache is None or cache.key != key:
        cache = SimpleNamespace(key=key, sources=sources, steps=(), step=None)
    # Motion eligibility is separate from local geometry ownership. Replacing
    # static zero-rate tensors does not rebuild the unchanged workspaces.
    if any(_live(v) or bool((torch.as_tensor(v) != 0).any()) for v in motion):
        cache.motion_key, cache.motion, cache.stationary = motion_key, motion, False
        provider._fluxbridgeDensity = cache
        return None
    reusable = {}
    if previous is not None and previous.key[0] == common:
        reusable = dict(zip(previous.key[1], previous.steps))
    plans = []
    for body, geom in zip(bodies, geometry):
        step = reusable.get(geom)
        if step is not None and compatible(step):
            plans.append(step)
            continue
        rep = body.reps[0]
        points = _surfaceLoop(rep) if type(rep) is SurfaceRep else None
        if type(rep) is SurfaceRep and points is None:return None
        plans.append((rep, points))
    # Qualify the complete stack before preparing any new evaluator. Mixed
    # boxes/surfaces keep the existing provider-wide compute precision.
    candidates = []
    for plan in plans:
        if hasattr(plan, 'query_count'):
            candidates.append(plan)
            continue
        rep, points = plan
        options = dict(backend='native', device=str(state.positions.device),
            kernel=families[kernel], precision=str(dtype).removeprefix('torch.'),
            bundle='wcsph_extended' if extended else 'wcsph', laplacian_activity=True,
            cover_mode='gradient' if extended else 'area')
        if type(rep) is BoxRep:
            evaluator = PolygonEvaluator.box(rep.lo.detach().cpu().numpy(),rep.hi.detach().cpu().numpy(),solid=rep.solid,**options)
        else:
            evaluator = PolygonEvaluator(points,solid='outside' if rep.background else 'inside',**options)
        candidates.append(evaluator)
    n = len(state.positions)
    def capacity(evaluator):return n*len(evaluator.geometry.elements)
    # Every query can meet at most all segments of its body's fixed loop.
    # Preflight all body workspaces before allocating any new one.
    required = sum(v.array_bytes if hasattr(v, 'query_count') else v.simulation_bytes(n, capacity(v))
                   for v in candidates)
    if required > MAX_BYTES:
        raise ValueError('FluxBridge wall stack exceeds workspace/snapshot budget')
    steps = tuple(v if hasattr(v, 'query_count') else v.simulation(n, capacity(v)) for v in candidates)
    cache.steps, cache.step = steps, steps[0]  # first workspace retained for compatibility/debugging
    cache.motion_key, cache.motion, cache.stationary = motion_key, motion, True
    provider._fluxbridgeDensity = cache
    return steps


def _captureGuard(provider):
    """Freeze every body's ownership, allowing in-place query/support/pose updates."""
    bodies, rigid = tuple(provider.bodies), tuple(provider.rigidBodies)
    reps = tuple(b.reps[0] for b in bodies)
    sources = tuple(v for rep in reps for v in _geometrySources(rep))
    geometry = tuple(_token(v) for v in sources)
    motion = tuple(v for rb in rigid for v in (rb.linearVelocity, rb.angularVelocity))
    motion_key = tuple(_token(v) for v in motion)
    poses = tuple((rb.centerOfMass, rb.orientation) for rb in rigid)
    policies = tuple(_geometryPolicy(rep) for rep in reps)
    def check():
        changed = (provider.backend != 'native' or provider.box_mode != 'polygon'
                   or len(provider.bodies) != len(bodies) or len(provider.rigidBodies) != len(rigid))
        if not changed:
            changed = any(b is not old or rb is not oldrb or len(b.reps) != 1
                          or b.reps[0] is not rep or b.periodic is not None
                          or _geometryPolicy(rep) != policy or rb.representation is not b
                          or getattr(rb, 'dynamic', True)
                          or rb.centerOfMass is not pose[0] or rb.orientation is not pose[1]
                          for b, old, rb, oldrb, rep, policy, pose in
                          zip(provider.bodies, bodies, provider.rigidBodies, rigid, reps, policies, poses))
        if (changed or tuple(_token(v) for rep in reps for v in _geometrySources(rep)) != geometry
                or tuple(_token(v) for rb in rigid for v in (rb.linearVelocity, rb.angularVelocity)) != motion_key):
            raise RuntimeError('FluxBridge density capture scope changed; recreate the graph')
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
        extra = _extraBytes(step, len(supports), supports.element_size(), differentiating, 'density')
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
        extra = _extraBytes(step, len(supports), supports.element_size(), differentiating, 'moments')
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
        extra = _extraBytes(step, n, supports.element_size(), differentiating, 'laplacian')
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
        extra = _extraBytes(step, n, supports.element_size(), differentiating, 'wall')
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


def _inputs(provider, state, steps):
    dtype = steps[0].evaluator.dtype
    kin = provider.scene.kinematics(state.positions.to(dtype), dtype=dtype)
    supports = state.supports.to(dtype).contiguous()
    from ...utils.stepDecisions import recordingStepDecisions
    guard = _captureGuard(provider) if recordingStepDecisions() is not None else None
    kinds = getattr(state, 'kinds', None)
    allowed = None if kinds is None else kinds.to(device=state.positions.device) == 0
    controls = tuple((_geometrySources(b.reps[0]), guard, allowed) for b in provider.bodies)
    return kin, supports, controls


def _evaluate(provider, state, steps, kind):
    kin, supports, controls = _inputs(provider, state, steps)
    local = tuple(kin.local[i].contiguous() for i in range(len(steps)))
    differentiating = tuple(_live(x) or _live(supports) for x in local)
    if len(steps) > 1:
        # Enforce one combined active workspace/product/snapshot budget before
        # updating any body. Per-body autograd functions keep their own guards.
        n, scalar = len(supports), supports.element_size()
        required = sum(step.array_bytes + _extraBytes(step, n, scalar, diff, kind)
                       for step, diff in zip(steps, differentiating))
        channels = {'density': 1, 'moments': 7, 'laplacian': 1, 'wall': 12}[kind]
        required += len(steps)*n*(channels*scalar + (8 if kind in ('laplacian','wall') else 0))
        if kind == 'density':required += n*scalar  # owned body sum
        if required > MAX_BYTES:
            raise ValueError('FluxBridge wall stack exceeds workspace/snapshot budget')
    operation = {'density': _Density, 'moments': _Moments, 'laplacian': _Laplacian, 'wall': _WallChannels}[kind]
    values = tuple(operation.apply(step, x, supports, control, diff)
                   for step, x, control, diff in zip(steps, local, controls, differentiating))
    return kin, supports, values


def _extraBytes(step, n, scalar, differentiating, kind):
    if kind == 'density':
        extra = n*(5*scalar+2)+16
        if differentiating and not hasattr(step, '_density_vjp_buffers'):extra += 3*n*scalar
    elif kind == 'moments':
        extra = n*((24 if differentiating else 6)*scalar+2)+16
        if differentiating and not hasattr(step, '_moment_buffers'):extra += (18*step.pair_capacity+48*n)*scalar
    elif kind == 'laplacian':
        extra = n*(4 if differentiating else 1)*scalar+10*n+16
        if differentiating and not hasattr(step, '_laplacian_buffers'):extra += (3*step.pair_capacity+13*n)*scalar
    else:
        extra = n*(44 if differentiating else 11)*scalar+10*n+16
        if differentiating:
            for attr, pairs, queries in (('_moment_buffers',18,48),('_laplacian_buffers',3,13),('_extra_buffers',12,34)):
                if not hasattr(step, attr):extra += (pairs*step.pair_capacity+queries*n)*scalar
    return extra


def densityIntegral(provider, state, kernel, support):
    """Owned sum of W integrals in the qualified box scope; otherwise retain Scene."""
    steps = _selectedWorkspace(provider, state, kernel, support)
    if steps is None:return None
    _, _, values = _evaluate(provider, state, steps, 'density')
    return values[0] if len(values) == 1 else torch.stack(values).sum(0)


def _joinOutputs(outputs):
    if len(outputs) == 1:return outputs[0]
    return {key: torch.cat([out[key] for out in outputs], dim=0) for key in outputs[0]}


def momentIntegrals(provider, state, kernel, support):
    """Owned unscaled per-body W moments, with live Scene frame transforms."""
    steps = _selectedWorkspace(provider, state, kernel, support)
    if steps is None:return None
    kin, _, values = _evaluate(provider, state, steps, 'moments')
    out = _joinOutputs([_worldMoments(provider, value, i) for i, value in enumerate(values)])
    return SimpleNamespace(out=out, adj=SimpleNamespace(_kinematics=kin))


def _worldMoments(provider, values, body_index=0):
    rotation = provider.bodies[body_index].pose.R.to(values)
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
    """Owned physical Laplacian and raw activity with existing common-H scaling."""
    steps = _selectedWorkspace(provider, state, kernel, support)
    if steps is None:return None
    kin, supports, values = _evaluate(provider, state, steps, 'laplacian')
    common_support = support.to(supports) if isinstance(support, torch.Tensor) else support
    ratio = (supports/common_support).square()
    out = _joinOutputs([{'lap': (value*ratio)[None], 'activity': activity[None]} for value, activity in values])
    return SimpleNamespace(out={'lap': out['lap']}, _fluxbridgePhysicalLap=True,
                           _fluxbridgeLaplacianActivity=out['activity'], adj=SimpleNamespace(_kinematics=kin))


def wallIntegrals(provider, state, kernel, support):
    """One owned per-body W/Laplacian/first-moment/cover wall-stage snapshot."""
    steps = _selectedWorkspace(provider, state, kernel, support, extended=True)
    if steps is None:return None
    kin, supports, values = _evaluate(provider, state, steps, 'wall')
    common_support = support.to(supports) if isinstance(support, torch.Tensor) else support
    ratio = (supports/common_support).square()
    outputs = []
    for i, (value, activity) in enumerate(values):
        out = _worldMoments(provider, value, i)
        rotation = provider.bodies[i].pose.R.to(value)
        c, s = rotation[0, 0], rotation[1, 0]
        def rotate(a,b):return torch.stack((c*a-s*b,s*a+c*b),dim=-1)[None]
        out['m1'] = rotate(*value[7:9])
        out['cover'] = rotate(*value[9:11])  # direct normalized-cone units
        out['lap'] = (value[6]*ratio)[None]
        out['activity'] = activity[None]
        outputs.append(out)
    out = _joinOutputs(outputs)
    activity = out.pop('activity')
    return SimpleNamespace(out=out, adj=SimpleNamespace(_kinematics=kin), _fluxbridgeW=True,
                           _fluxbridgePhysicalLap=True, _fluxbridgeLaplacianActivity=activity)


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
