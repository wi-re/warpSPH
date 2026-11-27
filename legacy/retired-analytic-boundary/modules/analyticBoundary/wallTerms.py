"""The wall terms of the analytic-boundary flavour of the delta+ scheme (formulas of `DeltaSPH2D.rhs`, validated
against the boundary-particle scheme; derivations in warpSPHBoundaries docs/derivation.md and
docs/dfsph-validation.md s.7).

With W the kernel, mu the wall mass density (`analyticWallMass`, 1 = the fluid's own packing), the provider's
aggregates at a fluid particle i, per body b (all arrays [B, N, ...], raw: this module applies the factors):

    lam    = int_solid W dA                    completeness of the wall
    G      = mu grad_i lam                     wall normal times a magnitude (the pair sum of wall particles V_b grad W)
    A(a1)  = mu int_solid (a1 . y) grad_i W    the hydrostatic extrapolation, a1 = rho0 (g - a_wall)
    lap    = int_solid Laplace-weight         the exact wall Laplacian (free-slip / mirror viscosity)

    continuity     d rho / dt   += sum_b 2 rho ((v - u_b) . n_b) |G_b|            (free-slip mirror: the wall continuum moves with u_b)
    pressure       a            += - sum_b [ (p^+ + s p) G_b + A_eff ] / rho        (Antuono switch s; p_b >= 0 clamp on the hydrostatic part)
    viscosity      a            += - 2 (fac / 8) mu / rho * dl * ...                 laplacian (free slip) or noslipMirror (antisymmetric mirror)

with n_b = G_b / |G_b|, fac = alpha c0 H / xi, dl = lap_factor(H) * lap_b.  Gravity is taken uniform (the wall
pressure condition needs a1 at the particle).
"""
from dataclasses import dataclass
from typing import Any, List

import torch

from ...utils.syncFree import deviceConstant

from warpSPHCore import KernelFunctions

from ...boundary.provider import bindBodies
from ...configurations.region import BCType

__all__ = ['WallState', 'evaluateWall', 'resolveWall', 'wallDensity', 'wallDivergence', 'wallAlphaCorrection', 'wallPressureAccelerationOmni', 'wallContinuity', 'wallPressureAcceleration', 'wallViscousAcceleration', 'viscousPrefactor', 'wallLoads']

F64 = torch.float64
FAMILY = {KernelFunctions.Wendland2: 'w2', KernelFunctions.Wendland4: 'w4'}
XI = {KernelFunctions.Wendland2: 2.8213846683502197, KernelFunctions.Wendland4: 3.56734561920166}      # warpSPHCore sphKernel_xi(kernel, 2D)


@dataclass
class WallState:
    agg: Any                    # the provider's aggregate (FusedWall): .out, .evaluate, .cone_area
    kin: Any                    # BodyKinematics of all bodies at the particle positions
    lam: torch.Tensor           # [B, N]
    G: torch.Tensor             # [B, N, 2]
    A: torch.Tensor             # [B, N, 2]
    near: torch.Tensor          # [N] 1 where any wall is within the support
    pinned: List[bool]          # per body: the wall velocity is pinned to zero (BCType.zeros)
    mirror: List[bool]          # per body: antisymmetric mirror (no-slip) instead of free slip
    dtype: Any
    support: float = 0.0        # the (constant) kernel support the aggregates were evaluated for
    wm: float = 1.0             # the wall mass density factor
    omega: Any = None           # [B] angular velocity of every body (the rigid wall velocity of a rotating body: friction), or None


def resolveWall(state, config, schemeConfig, adjacency, wall=None, *, profiles=('tens',)):
    """The wall of a module's wall term: `wall` when the caller passes it, else the aggregates of the scheme's boundary provider at these positions (shared through
    the `evaluateWall` cache), else `None` (boundary particles, or no wall). The one convention of every module that takes a `wall` argument: `wall=None` never means
    "skip the wall" on a scene that has analytic bodies; `wall=False` does (an explicit "no wall": a solve that leaves the wall out, `omniIncompressible`'s divergence solve)."""
    if wall is False:
        return None
    if wall is not None:
        return wall
    if hasattr(schemeConfig, 'fluxbridgeDomain'):
        from .fluxbridgeDevice import resolveFluxBridgeWall
        return resolveFluxBridgeWall(state, config, schemeConfig)
    provider = getattr(schemeConfig, 'boundaryProvider', None)
    if provider is None:
        return None
    from ..gravity import computeGravity
    return evaluateWall(provider, state, config, schemeConfig, computeGravity(state, config, schemeConfig, adjacency),profiles=profiles)


def _policies(provider):
    """(pinned zero velocity, no-slip mirror) per analytic body from the BCType of its RigidBody."""
    pinned, mirror = [], []
    for rb in provider.rigidBodies:
        if rb.kind == BCType.extended:
            raise NotImplementedError('BCType.extended has no analytic counterpart (open boundaries are out of scope)')
        pinned.append(rb.kind == BCType.zeros)
        mirror.append(rb.kind != BCType.freeSlip)            # noSlip, constant (the wall particles keep the body velocity: an effective no-slip), zeros
    return pinned, mirror


def _token(v):
    if isinstance(v, torch.Tensor):
        return (id(v), v._version)
    return tuple(_token(u) for u in v) if isinstance(v, (tuple, list)) else v


def _wallPinned(provider):
    """per analytic body: the wall velocity is pinned to zero (BCType.zeros)."""
    return _policies(provider)[0]


def evaluateWall(provider, state, config, schemeConfig, gravity, *, profiles=('tens',)):
    """The wall aggregates at the fluid particles of `state`. `gravity`: [N, 2] or [2], uniform. The last evaluation is kept
    while the positions (storage and version) and every body's integrated state are unchanged, so the right-hand side, the
    surface detector and the shifting share one provider call per position set.
    Explicit empty profiles omit tensile preparation; cached supersets can serve
    smaller requests, while missing profiles trigger a fresh evaluation.
    """
    profiles=tuple(profiles)
    if profiles not in ((),('tens',)):
        raise ValueError('Wall-stage profiles must be empty or select tensile')
    from ..gravity import bodyForceVector
    x0 = state.positions
    representations = tuple(rep for body in getattr(getattr(provider, 'scene', None), 'bodies', ()) for rep in body.reps)
    geometry = tuple((id(rep), _token(getattr(rep, 'vertices', None)),
                      _token(getattr(rep, 'edges', None)), _token(getattr(rep, 'lo', None)),
                      _token(getattr(rep, 'hi', None)), getattr(rep, 'background', None), getattr(rep, 'solid', None)) for rep in representations)
    controls = (x0, state.supports, gravity, getattr(state, 'kinds', None),
                *(v for rep in representations for v in (getattr(rep, 'vertices', None), getattr(rep, 'edges', None),
                                                       getattr(rep, 'lo', None), getattr(rep, 'hi', None))),
                *(v for rb in provider.rigidBodies for v in
                  (rb.centerOfMass, rb.orientation, rb.linearVelocity, rb.angularVelocity)))
    # Never reuse a tape across a new reverse/forward evaluation, or bake a
    # warmed eager aggregate into a captured graph. Continuous inputs remain
    # attached to the fresh operator path.
    differentiating = any(isinstance(v, torch.Tensor) and
                          (v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None)
                          for v in controls)
    capturing = x0.is_cuda and torch.cuda.is_current_stream_capturing()
    cacheable = not (differentiating or capturing)
    key = (geometry, _token(state.supports), _token(getattr(state, 'kinds', None)), _token(gravity), config.kernel,
           getattr(schemeConfig, '_analyticSupport', None),
           getattr(schemeConfig, 'analyticWallMass', 1.0),
           getattr(schemeConfig, 'analyticWallPressure', 'hydrostatic'),
           schemeConfig.fluid.restDensity, getattr(schemeConfig, 'bodyForceAtWall', True),
           _token(bodyForceVector(schemeConfig)),
           id(provider), x0._version, tuple(x0.shape),
           tuple((_token(rb.centerOfMass), _token(rb.orientation), _token(rb.linearVelocity),
                  _token(rb.angularVelocity), rb.kind) for rb in provider.rigidBodies), profiles)
    hit = getattr(provider, '_wallCache', None)
    if (cacheable and hit is not None and hit[0][:-1] == key[:-1] and hit[1] is x0
            and all(p in hit[0][-1] for p in profiles)):
        return hit[2]
    wall = _evaluateWall(provider, state, config, schemeConfig, gravity, profiles)
    if cacheable:
        # Tokens include object identities. Keep every keyed tensor/representation
        # alive so a freed object's reused Python id cannot produce a false hit.
        out = getattr(getattr(wall,'agg',None),'out',None)
        available = profiles if out is None else (('tens',) if 'tens' in out else ())
        provider._wallCache = ((*key[:-1],available), x0, wall, controls, representations)
    else:
        provider._wallCache = None
    return wall


def _wallHydrostaticField(gravity, acceleration, restDensity):
    """Uniform pressure-gradient field in the consumed rigid-frame precision.

    This is rho0 (g - a_wall); all continuous tensor controls remain attached.
    The normal-pressure projection retains its separate existing FP64 contract.
    """
    g = torch.as_tensor(gravity).to(device=acceleration.device, dtype=acceleration.dtype)
    g = g.reshape(-1, 2)[0] if g.dim() > 1 else g
    return restDensity * (g[None, None, :] - acceleration)


def _wallFirstGradient(aggregate, field):
    """Contract the selected W moment with a live world-frame field."""
    if getattr(aggregate, '_fluxbridgeW', False):
        covariance = aggregate.out['Cov']
        # The normal projection keeps its protected precision above. The
        # existing native contraction narrows the completed field at this
        # boundary and returns the provider's compute/storage precision.
        return torch.einsum('bna,bnaj->bnj', field.to(covariance), covariance)
    from warpSPHBoundaries.scene import WallOutput
    return aggregate.evaluate((WallOutput('A', 0, 'a1g1'),), a1=field)['A']


def _evaluateWall(provider, state, config, schemeConfig, gravity, profiles=('tens',)):
    bindBodies(provider, provider.rigidBodies, dtype=provider.compute_dtype(state) if hasattr(provider, 'compute_dtype') else F64)
    pinned, mirror = _policies(provider)
    wm = float(getattr(schemeConfig, 'analyticWallMass', 1.0))
    support = float(getattr(schemeConfig, '_analyticSupport', None) or state.supports.max())
    from .fluxbridgeDensity import wallIntegrals, combineProfiles
    agg = wallIntegrals(provider,state,config.kernel,support)
    if agg is None:
        agg = provider.aggregate(state,support,config.kernel,laplacian=True,fixedAdjacency=True)
    else:
        # W, Laplacian and cone values come from one canonical update. Retain
        # only explicitly requested profiles and the existing contact geometry.
        retained = provider.profiles(state,support,config.kernel,profiles=profiles,fixedAdjacency=True)
        agg = combineProfiles(agg,retained)
    # Fixed adjacency already evaluated these live query/body transforms.
    # Reusing that same-stage frame avoids a second FP32 -> FP64 query copy
    # and a false kinematics-cache miss. Other providers keep the old path.
    kin = getattr(getattr(agg, 'adj', None), '_kinematics', None)
    if kin is None:
        kin = provider.scene.kinematics(state.positions.to(F64))
    normalPressure = getattr(schemeConfig, 'analyticWallPressure', 'hydrostatic') == 'normal'
    field_dtype = F64 if normalPressure else agg.out['lam'].dtype
    g = torch.as_tensor(gravity).to(device=state.positions.device, dtype=field_dtype)
    g = g.reshape(-1, 2)[0] if g.dim() > 1 else g
    from ..gravity import bodyForceVector
    f = bodyForceVector(schemeConfig)
    if f is not None and getattr(schemeConfig, 'bodyForceAtWall', True):
        g = g + deviceConstant(f[:2], g.dtype, g.device)            # dp/dn = rho (g + f - a_w) . n: a uniform body force acts on the fluid at a wall like gravity (not hydrostatic in the density diffusion)
    a1 = (schemeConfig.fluid.restDensity * (g[None, None, :] - kin.acceleration) if normalPressure else
          _wallHydrostaticField(g, kin.acceleration.to(field_dtype), schemeConfig.fluid.restDensity))
    lam, G = wm * agg.out['lam'], wm * agg.out['G']
    if normalPressure:
        # the wall pressure condition on the NORMAL only (dp/dn = rho (g - a_w) . n, the boundary-particle flavour's ghost extrapolation): no tangential
        # pressure gradient is imposed on the fluid next to the wall, so a fluid that is not in hydrostatic balance (the free fall of a dam break
        # from a uniform density) feels no tangential force
        # Preserve the existing normal-projection precision/zero guard.
        projectionG = G.to(F64)
        nb = projectionG / projectionG.norm(dim=2, keepdim=True).clamp(min=1e-300)
        a1 = (a1 * nb).sum(-1, keepdim=True) * nb
    A = wm * _wallFirstGradient(agg, a1)
    near = lam.sum(0) > 1e-9
    omega = torch.stack([torch.as_tensor(b.angularVelocity).to(agg.out['lam'].dtype) for b in provider.scene.bodies])
    return WallState(agg, kin, lam, G, A, near, pinned, mirror, state.positions.dtype, support, wm, omega)


def _wallVelocity(wall, bi):
    return torch.zeros_like(wall.kin.velocity[bi]) if wall.pinned[bi] else wall.kin.velocity[bi]


def wallDensity(wall):
    """The wall's share of the summation density, `wm * int W dA` summed over the bodies (the boundary particles' `sum_k V_k W_ik`)."""
    return wall.lam.sum(0).to(wall.dtype)


def wallDivergence(wall, field, bodyVelocity=False):
    """The wall's share of the difference-form SPH divergence `sum_j V_j (f_j - f_i) . grad W_ij`: `sum_b (f_b - f_i) . G_b`, `G_b = wm int grad W dA`. `f_b` is the body's velocity at
    the particle with `bodyVelocity` (a velocity field: the wall moves with its body, zero for a body pinned to zero velocity), else 0 (a field the wall rows do not carry, the
    pressure acceleration: a static wall takes no reaction)."""
    f = field.to(F64)
    out = -(f * wall.G.sum(0)).sum(1)
    if bodyVelocity:
        for bi in range(wall.G.shape[0]):
            out = out + (_wallVelocity(wall, bi) * wall.G[bi]).sum(1)
    return out.to(wall.dtype)


def wallAlphaCorrection(wall, gradSum, rho):
    """The wall in the IISPH diagonal `alpha_i = -[ |sum_j V_j grad W_ij|^2 / rho_i + V_i sum_j (V_j^2 / m_j) |grad W_ij|^2 ]` (`modules/incompressible/wp_alpha.py`): the wall adds `G = sum_b G_b`
    to the vector sum only (a static wall takes no reaction, so the second sum has no wall part), `-(2 gradSum . G + |G|^2) / rho_i`, with `gradSum` the fluid's `sum_j V_j grad W_ij`."""
    G = wall.G.sum(0)
    return (-(2.0 * (gradSum.to(F64) * G).sum(1) + (G * G).sum(1)) / rho.to(F64)).to(wall.dtype)


def wallContinuity(wall, rho, v):
    """d rho / dt of the wall (free-slip mirror), summed over the bodies in body order."""
    from .fluxbridgeDevice import FluxBridgeWall
    if isinstance(wall, FluxBridgeWall): return wall.continuity(rho, v)
    from ...native import backend
    from warpSPHBoundaries.native.backend import is_native
    values = (wall.G, wall.kin.velocity, rho, v)
    if (backend() == 'native' and is_native() and rho.is_cuda
            and wall.dtype in (torch.float32, torch.float64)
            and all(t.dtype == wall.dtype and t.device == rho.device for t in values)
            and all(t.stride(-1) == 1 for t in (wall.G, wall.kin.velocity, v))):
        from .continuity import continuity
        pinned = deviceConstant(tuple(wall.pinned), torch.bool, rho.device)
        return continuity(wall.G, wall.kin.velocity, rho, v, pinned)
    if wall.dtype == torch.float32:
        # For representable FP32 gradients, |G| >= 1e-300 whenever G != 0.
        # Thus (v_rel . (G / |G|)) |G| = v_rel . G, including the zero limit.
        # Keep the closure in FP32 and avoid an underflowing normal denominator.
        G = wall.G.to(wall.dtype)
        velocity = v.to(wall.dtype)
        density = rho.to(wall.dtype)
        out = torch.zeros_like(density)
        for bi in range(G.shape[0]):
            relative = velocity - _wallVelocity(wall, bi).to(wall.dtype)
            out = out + (density + density) * (relative * G[bi]).sum(1)
        return out
    rho64, v64 = rho.to(F64), v.to(F64)
    out = torch.zeros_like(rho64)
    for bi in range(wall.G.shape[0]):
        gm = wall.G[bi].norm(dim=1)
        nb = wall.G[bi] / gm.clamp(min=1e-300)[:, None]
        out = out + 2.0 * rho64 * ((v64 - _wallVelocity(wall, bi)) * nb).sum(1) * gm
    return out.to(wall.dtype)


def wallPressureThreshold(wallMass, h, dtype, device):
    """Squared hydrostatic clamp scale; tensor support/mass remain live.

    Fixed configuration rounds once to the compute dtype. FP32 retains the
    normal-finite threshold guard used by the pressure acceleration operator.
    """
    def scalar(value):
        if isinstance(value, torch.Tensor):
            return value.to(device=device, dtype=dtype)
        return deviceConstant([value], dtype, device)[0]
    if not isinstance(wallMass, torch.Tensor) and not isinstance(h, torch.Tensor):
        import math
        threshold = (1e-5 * wallMass / h) ** 2
        if dtype == torch.float32:
            limits = torch.finfo(dtype)
            if not math.isfinite(threshold) or not limits.tiny <= threshold <= limits.max:
                raise ValueError('FP32 wall pressure requires a normal finite squared clamp threshold')
        return scalar(threshold)
    eps = scalar(1e-5) * scalar(wallMass) / scalar(h)
    threshold = eps.square()
    if dtype == torch.float32:
        torch._assert_async((threshold >= torch.finfo(dtype).tiny) & threshold.isfinite(),
                            'FP32 wall pressure requires a normal finite squared clamp threshold')
    return threshold


def wallPressureAcceleration(wall, P, switch, rho, wallMass=1.0, h=1.0, clamp=True, perBody=False):
    """The pressure force of the wall: a = - sum_b [(p^+ + s p) G_b + A_eff,b] / rho. `switch`: the Antuono switch s (+1 / -1) per particle. `perBody`: the [B, N, 2] terms of the bodies instead of their sum."""
    from .fluxbridgeDevice import FluxBridgeWall
    if isinstance(wall, FluxBridgeWall): return wall.pressure(P, switch, rho, clamp=clamp, perBody=perBody)
    if wall.dtype == torch.float32:
        pressure, sign, density = (x.to(wall.dtype) for x in (P, switch, rho))
        A, G = wall.A.to(wall.dtype), wall.G.to(wall.dtype)
        pp = pressure.clamp_min(0)
        if clamp:
            threshold = wallPressureThreshold(wallMass, h, wall.dtype, P.device)
            q = (A * G).sum(2) / (G * G).sum(2).clamp_min(threshold)
            # For q < 0: (1 - clamp(pp / -q, 0, 1)) q = min(q + pp, 0).
            # Keep q < 0 explicit: q=pp=0 has the original inactive derivative.
            # clamp_max also retains the original upper-clamp tie derivative.
            removed = torch.where(q < 0, (q + pp[None]).clamp_max(0), torch.zeros_like(q))
            A = A - removed[:, :, None] * G
        acc = -((pp + sign * pressure)[None, :, None] * G + A) / density[None, :, None]
        return acc if perBody else acc.sum(0)
    P64, s64, rho64 = P.to(F64), switch.to(F64), rho.to(F64)
    pp = P64.clamp(min=0)
    A, G = wall.A, wall.G
    if clamp:                                              # p_b >= 0: remove (1 - theta) q G of the hydrostatic offset q (docs/dfsph-validation.md s.7)
        eps = 1e-5 * wallMass / h
        q = (A * G).sum(2) / (G * G).sum(2).clamp(min=eps * eps)
        theta = torch.where(q < 0, (pp[None] / (-q).clamp(min=1e-300)).clamp(0.0, 1.0), torch.ones_like(q))
        A = A - ((1.0 - theta) * q)[:, :, None] * G
    wallTerm = (pp + s64 * P64)[None, :, None] * G + A
    acc = -wallTerm / rho64[None, :, None]
    return acc.to(wall.dtype) if perBody else acc.sum(0).to(wall.dtype)


def wallPressureAccelerationOmni(wall, P, rho, rho0, wallMass=1.0, h=1.0, perBody=False, gradient=None, clampPressure=True):
    """The pressure force of the wall in omniSPH's symmetric form (the fluid pairs `-sum_j V_j (p_i / rho_i^2 + p_j / rho_j^2) grad W_ij`, the wall a mirror: `p_b = p_i^+`, `rho_b = rho0`):
    `a = - sum_b [ (p^+ / rho_i^2 + p^+ / rho0^2) G_b + A_eff,b ]`, with the hydrostatic offset `A_b = int (a1 . y) grad W dA`, `a1 = rho_i (g - a_w)` (so `A_i = rho_i / rho0` times the
    `WallState`'s, evaluated at `rho0`) clamped so the wall pressure `p_i + q` stays >= 0 as in `wallPressureAcceleration`. Differs from the delta+ form (`-[(p^+ + s p) G + A] / rho_i`) by the
    density factors, which matter on under-dense wall rows. `DFSPH2D._boundary_accel` of the boundaries repo is the oracle (equal to ~1e-6).

    `gradient`: [N, 2], the MLS pressure gradient `a1` (`wallPressureMLS.MLSPressureFit.gradient`) in place of the hydrostatic one, `A_b = wm a1_d C_dj` with the provider's first moment tensor
    `C_dj = int y_d d_j W`, unclamped (DFSPH2D `wallPressure='linear'`: the extrapolated wall pressure is the fluid's own, there is no hydrostatic offset to bound)."""
    P64, rho64 = P.to(F64), rho.to(F64)
    pp = P64.clamp(min=0) if clampPressure else P64             # `clampPressure=False`: the signed pressure of a divergence-solve pressure (DFSPH2D `clamp=False`)
    G = wall.G
    if gradient is not None:
        A = wall.wm * torch.einsum('nd,bndj->bnj', gradient.to(F64), wall.agg.out['Cov'].to(F64))
    else:
        A = wall.A * (rho64 / float(rho0))[None, :, None]
        eps = 1e-5 * wallMass / h
        q = (A * G).sum(2) / (G * G).sum(2).clamp(min=eps * eps)
        theta = torch.where(q < 0, (pp[None] / (-q).clamp(min=1e-300)).clamp(0.0, 1.0), torch.ones_like(q))
        A = A - ((1.0 - theta) * q)[:, :, None] * G
    acc = -((pp / rho64 ** 2 + pp / float(rho0) ** 2)[None, :, None] * G + A)
    return acc.to(wall.dtype) if perBody else acc.sum(0).to(wall.dtype)


def wallViscousAcceleration(wall, rho, v, fac, h, wallMass=1.0, kernel=KernelFunctions.Wendland2, perBody=False):
    """The wall term of the velocity diffusion of stage 11 through the exact wall Laplacian: free slip ('laplacian':
    the normal relative velocity along the wall normal) or the antisymmetric mirror ('noslipMirror'). `fac` is the
    reference dynamic prefactor of the pair term: rho0 alpha c_s h / xi
    for artificial viscosity or 8 rho0 nu for physical viscosity in 2D."""
    from warpSPHBoundaries.scene.viscosity import lap_factor
    rho64, v64 = rho.to(F64), v.to(F64)
    dl_all = wall.agg.out['lap'] if getattr(wall.agg, '_fluxbridgePhysicalLap', False) else lap_factor(h, FAMILY[kernel]) * wall.agg.out['lap']
    out = torch.zeros_like(v64)
    parts = []
    for bi in range(wall.G.shape[0]):
        gm = wall.G[bi].norm(dim=1)
        nb = wall.G[bi] / gm.clamp(min=1e-300)[:, None]
        dl = dl_all[bi]
        from .viscosity import mirrorViscousAcceleration
        part = mirrorViscousAcceleration(v64, _wallVelocity(wall, bi), nb, dl * wall.near,
            viscosity=fac / 8, wallVolume=wallMass, density=rho64, freeSlip=not wall.mirror[bi])
        out = out + part
        parts.append(part)
    return torch.stack(parts).to(wall.dtype) if perBody else out.to(wall.dtype)


def viscousPrefactor(schemeConfig, config, h):
    """Reference dynamic coefficient shared by the projected pair and wall terms.

    rho0 alpha c_s h / xi (artificial) or 8 rho0 nu (physical, 2D).
    The shear-carrying Morris term has no exact wall Laplacian here.
    """
    from ...enumTypes import ViscosityTerm
    dp = schemeConfig.diffusionParams
    if getattr(dp, 'viscousTerm', ViscosityTerm.monaghanGingold) == ViscosityTerm.morris1997 and not dp.inviscid:
        raise NotImplementedError('the Morris viscosity has no analytic-wall term')
    rho0 = float(schemeConfig.fluid.restDensity)
    if dp.inviscid:
        return rho0 * float(dp.inviscidAlpha) * float(schemeConfig.fluid.fixedSoundSpeed) * float(h) / XI[config.kernel]
    return rho0 * 8.0 * float(dp.viscidNu)


def wallLoads(accP, accV, x, m, centers):
    """The load of the fluid on every analytic body from the per-body particle accelerations of the wall terms, accP / accV [B, N, 2] (pressure, viscous): the reaction is -m a, acting at the fluid particle
    (the reference solver's lever, `DeltaSPH2D._load`; the fluid angular momentum balance, so the torque is conserved between the walls). Returns [2, B, 3] = (term) x (body) x (Fx, Fy, torque z
    about `centers` [B, 2]); 2D force per unit depth. The no-penetration impulse (a velocity correction inside the step) is not booked."""
    # Ordinary arithmetic in the promoted input dtype: FP32 inputs need no
    # wider accumulator. Keep mixed-precision controls live and untruncated.
    dtype = x.dtype
    for value in (m, centers, accP, accV):
        dtype = torch.promote_types(dtype, value.dtype)
    if dtype not in (torch.float32, torch.float64):
        dtype = F64  # Other storage precisions retain the protected contract.
    x, m, centers = x.to(dtype), m.to(dtype), centers.to(dtype)
    r = x[None] - centers[:, None, :]
    out = []
    for acc in (accP, accV):
        F = -m[None, :, None] * acc.to(dtype)
        tau = (r[..., 0] * F[..., 1] - r[..., 1] * F[..., 0]).sum(1)
        out.append(torch.cat([F.sum(1), tau[:, None]], 1))
    return torch.stack(out)
