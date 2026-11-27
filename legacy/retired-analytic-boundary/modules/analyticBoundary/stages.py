"""The analytic-boundary parts of the delta-SPH right-hand side (a boundary provider, no wall particles).

* `evaluateStageWall` -- the kernel integrals over the solid at the fluid particles, once per right-hand-side evaluation; `modules/analyticBoundary` turns
  them into the wall terms of the stages that follow (None without analytic bodies: the particle path is then untouched).
* `wallPressureViscousAcceleration` -- the wall pressure condition with the viscous term (the boundaries repo's `wallPressureViscous`).
* `bookWallLoads` -- the load of the fluid on every analytic body, booked on the `RigidBody` for diagnostics and for the free bodies.
"""

import torch

from . import evaluateWall, wallLoads, wallPressureAcceleration
from ..deltaSPH import computeVelocityDiffusion
from ..gravity import computeGravity
from ..pressure import antuonoSwitch
from warpSPHCore.profiling import record_function

__all__ = ['evaluateStageWall', 'wallPressureViscousAcceleration', 'bookWallLoads']


def evaluateStageWall(currentState, config, schemeConfig, adjacency):
    """The wall aggregates of this right-hand-side evaluation, or None without a boundary provider."""
    if hasattr(schemeConfig, 'fluxbridgeDomain'):
        from .fluxbridgeDevice import resolveFluxBridgeWall
        return resolveFluxBridgeWall(currentState, config, schemeConfig)
    provider = getattr(schemeConfig, 'boundaryProvider', None)
    if provider is None:
        return None
    if getattr(schemeConfig, 'analyticWallPressure', 'hydrostatic') == 'mls':
        raise NotImplementedError("analyticWallPressure='mls' is an omniIncompressible option (the delta+ wall pressure is hydrostatic or normal)")
    profiles=('tens',)
    shifting=getattr(schemeConfig,'shiftProperties',None)
    if shifting is not None:
        from ...configurations.moduleConfigurations.shifting import ShiftingScheme
        if (not shifting.active or shifting.iterations <= 0 or shifting.scheme == ShiftingScheme.none):
            profiles=()
    return evaluateWall(provider, currentState, config, schemeConfig,
        computeGravity(currentState, config, schemeConfig, adjacency),profiles=profiles)


def wallPressureViscousAcceleration(wall, schemeConfig, dvdt_diss, currentState):
    """The extra wall acceleration of ``wallPressureViscous`` (or None when it is off): at a no-slip wall the momentum balance gives grad p = rho (g + f - a_wall) +
    rho nu lap u, so the ghost pressure extends with the hydrostatic gradient (already in A) PLUS the particle's own viscous acceleration (fluid pairs + wall
    term): matters where the pressure is viscous-dominated (flow past a curved wall at low Re). Shape ``[B, N, dim]``."""
    if wall is None or not getattr(schemeConfig, 'wallPressureViscous', False):
        return None
    from .wallTerms import _wallFirstGradient
    a1v = (schemeConfig.fluid.restDensity * dvdt_diss.double())[None].expand(wall.G.shape[0], -1, -1).contiguous()
    Av = wall.wm * _wallFirstGradient(wall.agg, a1v)
    return -Av / currentState.densities.double()[None, :, None]


def bookWallLoads(wall, accVP, currentState, config, schemeConfig, adjacency, provider, *, wallViscosityParts=None):
    """Book the load of the fluid on every analytic body (pressure, wall viscous): the reaction to the wall terms. Only when asked for
    (`analyticWallLoads`) or when a body is dynamic (the free bodies need it).
    ``wallViscosityParts`` must be the mirror contributions from this same RHS,
    with its current inputs and approach policy; frozen stages leave it unset.
    """
    if hasattr(schemeConfig, 'fluxbridgeDomain'):
        if getattr(schemeConfig, 'analyticWallLoads', False): raise NotImplementedError('FluxBridge dam-break body loads are not yet wired')
        return
    if wall is None or not (getattr(schemeConfig, 'analyticWallLoads', False) or any(rb.dynamic for rb in provider.rigidBodies)):
        return
    with record_function("[warpSPH] - [deltaSPH - 16] analytic wall loads"):
        hWall, wm = wall.support, wall.wm
        if getattr(schemeConfig, 'wallViscosityClosure', 'mirror') == 'noslipMoment':
            # the no-slip moment closure's per-body term (its balance needs the fluid-only Morris acceleration of the particles)
            from ..analyticBoundary.wallViscosity import wallNoSlipAcceleration
            viscf = computeVelocityDiffusion(currentState, config, schemeConfig, adjacency, wall=False)
            accV = wallNoSlipAcceleration(currentState, config, schemeConfig, adjacency, wall, viscf, perBody=True)
        elif wallViscosityParts is not None:
            accV = wallViscosityParts
        else:
            from .viscosity import computeWallViscosity
            accV = computeWallViscosity(currentState, config, schemeConfig, wall, perBody=True)
        # Only the explicitly qualified native polygon route follows FP32.
        # Other geometry routes retain their protected FP64 load contract;
        # a live wider body center also promotes the qualified calculation.
        loadCenters = [rb.centerOfMass.reshape(2) for rb in provider.rigidBodies]
        if not hasattr(provider, 'compute_dtype') or provider.compute_dtype(currentState) != torch.float32:
            loadCenters = [center.to(torch.float64) for center in loadCenters]
        centers = torch.stack(loadCenters)
        # The fused native operator implements the ordinary delta-SPH pressure
        # law only. Other load laws and mixed storage retain their Torch path.
        from ...native import backend
        fused = (backend() == 'native' and currentState.positions.is_cuda
                 and not getattr(schemeConfig, 'pressureConsistent', False)
                 and accVP is None and hasattr(wall, 'G') and hasattr(wall, 'A')
                 and currentState.surfaceIndicators.dtype == torch.int32
                 and all(v.dtype == currentState.positions.dtype for v in
                         (wall.G, wall.A, currentState.pressures, currentState.densities,
                          currentState.masses, accV, centers)))
        if fused:
            from .pressureLoads import pressureLoads
            from .wallTerms import wallPressureThreshold
            threshold = wallPressureThreshold(wm, hWall, wall.G.dtype, wall.G.device)
            loads = pressureLoads(wall.G, wall.A, currentState.pressures,
                currentState.surfaceIndicators, currentState.densities, accV,
                currentState.positions, currentState.masses, centers, threshold)
        else:
            switch = antuonoSwitch(currentState.pressures, currentState.surfaceIndicators)
            if getattr(schemeConfig, 'pressureConsistent', False):
                # the load must not depend on the pressure level: only the deviation from the mean pressure of the fluid exerts a net force (`pressureConsistent`: the wall's symmetric term 2 (P - mean P) G + A)
                fl = currentState.kinds == 0
                Pload = currentState.pressures - (currentState.pressures * fl).sum() / fl.sum()                     # the mean over the fluid rows, without a boolean-mask gather (a host sync)
                accP = (-(2.0 * Pload.double()[None, :, None] * wall.G.double() + wall.A.double()) / currentState.densities.double()[None, :, None]).to(wall.dtype)
            else:
                accP = wallPressureAcceleration(wall, currentState.pressures, switch, currentState.densities, wallMass=wm, h=hWall, perBody=True)
            if accVP is not None:
                accP = accP + accVP.to(accP.dtype)
            loads = wallLoads(accP, accV, currentState.positions, currentState.masses, centers)
        for bi, rb in enumerate(provider.rigidBodies):
            cur = getattr(rb, 'load', None)
            if cur is not None and cur.shape == loads[:, bi, :].shape and cur.dtype == loads.dtype and cur.device == loads.device:
                cur.copy_(loads[:, bi, :])                       # in place: a CUDA-graph replay updates this tensor, a fresh one would be left at the state of the capture
            else:
                rb.load = loads[:, bi, :].clone()
