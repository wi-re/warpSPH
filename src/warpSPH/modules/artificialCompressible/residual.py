"""The ACSPH spatial residual: the right-hand sides of Eqs. (23) and (25)."""

from warpSPH.wallConfiguration import hasFluxBridgeWall

import torch
from warpSPHCore import (GradientScheme, OperationDirection, OperationProperties,
                         SupportScheme, WarpOperation, warpOperation)

from ..deltaSPH import computeVelocityDiffusion
from ..pressure import computePressureForceSurfaceAware
from .wallClosure import unilateralWallDivergence, unilateralWallForce


def pressureEvolution(view, config, schemeConfig, adjacency, k1, k2, diffusion, *,
                      divergence=None, taper=None):
    """Eq. (23): pressure rate, including canonical reflected-wall divergence.

    Supplying an existing fluid divergence shares pair work with a fused caller.
    Pressure smoothing is an explicit input; this term does not invent its wall
    boundary condition. All arrays retain their current precision and device.
    """
    if divergence is None:
        divergence = warpOperation(view,
            OperationProperties(kernel=config.kernel,operation=WarpOperation.Divergence,
                supportMode=SupportScheme.SuperSymmetric,operationMode=OperationDirection.AllToAll,
                gradientMode=GradientScheme.Difference),
            queryValues=view.velocities,domain=config.domain,adjacency=adjacency)
    if hasFluxBridgeWall(schemeConfig):
        from ..analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
        return resolveFluxBridgeWall(view,config,schemeConfig).pressure_rate(
            view,divergence,k1,k2,diffusion,taper)
    smoothing=diffusion if taper is None else diffusion*taper
    return -k1*view.densities*divergence+k2*smoothing


def spatialResidual(view, config, schemeConfig, adjacency, k1, k2, diffusion,
                     bodyForce, nu, unilateralWall=False, taper=None, preparedViscosity=False, pressure_step=0., pressure_base=None):
    """`(r_p, r_v)`: the right-hand sides of Eqs. (23) and (25) at `view`.

    Eq. (23):  Dp/Dtau = -k1 rho sum_j (v_j - v_i).gradW V_j + k2 D^p
    Eq. (25):  Dv/Dtau + Dv/Dt = -(1/rho) sum_j (p_i+p_j) gradW V_j
                                 + nu K sum_j (v_ij.x_ij)/|x_ij|^2 gradW V_j + f

    `diffusion` is `D^p`, passed in rather than computed here: it is frozen
    across the RK stages (Antuono/Jameson) and only re-evaluated once per
    dual-time iteration. `view.pressures` is expected to already carry the
    extrapolated wall values (`wallPressures`).
    """
    if hasFluxBridgeWall(schemeConfig):
        if unilateralWall and schemeConfig.acParams.cavitationProjection!='wall':
            raise ValueError("Request unilateral wall pressure with cavitationProjection='wall'")
        from .wp_residual import residentSpatialResidual
        return residentSpatialResidual(view,config,schemeConfig,adjacency,nu,k1,k2,diffusion,bodyForce,taper,pressure_step=pressure_step,pressure_base=pressure_base)
    if not isinstance(pressure_step,(int,float)) or isinstance(pressure_step,bool) or pressure_step!=0 or pressure_base is not None:
        raise ValueError('pressure_step requires the canonical pressure-clipped FluxBridge consumer')
    from ...enumTypes import ViscosityTerm
    if getattr(schemeConfig,'viscousTerm',ViscosityTerm.monaghanGingold) is not ViscosityTerm.monaghanGingold:
        raise NotImplementedError('ACSPH Morris viscosity requires the canonical FluxBridge consumer')
    rho = view.densities

    if (schemeConfig.acParams.fusedResidual and not unilateralWall
            and getattr(schemeConfig, 'boundaryProvider', None) is None):
        divV, pressure, visc, _ = fusedResidualTerms(view,config,schemeConfig,adjacency,nu,
            referenceVelocities=view.velocities if preparedViscosity else None)
        rP=pressureEvolution(view,config,schemeConfig,adjacency,k1,k2,diffusion,divergence=divV,taper=taper)
        return rP, pressure + visc + bodyForce

    divV = warpOperation(
        view,
        OperationProperties(kernel=config.kernel, operation=WarpOperation.Divergence,
                            supportMode=SupportScheme.SuperSymmetric,
                            operationMode=OperationDirection.AllToAll,
                            gradientMode=GradientScheme.Difference),
        queryValues=view.velocities, domain=config.domain, adjacency=adjacency)
    if unilateralWall:
        divV = unilateralWallDivergence(view, config, adjacency, divV)
    rP=pressureEvolution(view,config,schemeConfig,adjacency,k1,k2,diffusion,divergence=divV,taper=taper)

    # The shared pressure operator already returns acceleration,
    # `-sum_j V_j p_ij gradW / rho_i` (Eq. 25). The unilateral wrapper is a
    # linear combination of that same acceleration. Dividing again would
    # weaken pressure support by rho_i; rho0=1 tests cannot reveal it.
    if unilateralWall:
        rV = unilateralWallForce(view, config, schemeConfig, adjacency)
    else:
        rV = computePressureForceSurfaceAware(view, config, schemeConfig, adjacency)

    rV = rV + viscosity(view, config, adjacency, nu,preparedViscosity=preparedViscosity)

    return rP, rV + bodyForce


def fusedResidualTerms(view,config,schemeConfig,adjacency,nu,fluidDiv=None,referenceVelocities=None):
    """Same separate sums as the existing operators, sharing their pair loop.

    The optional fluidDiv is used only by an explicit acoustic-damper caller.
    Analytic/unilateral wall closures stay on their existing path.
    """
    from .wp_residual import fusedPairSums
    from ..mdbc.viscosityVelocity import computeViscosityBoundaryVelocities
    rho0,nuScalar,nuVaries=viscosityScalars(view.densities,nu)
    reference=referenceVelocities
    if reference is None:
        reference=computeViscosityBoundaryVelocities(view,config,schemeConfig,
            adjacency=adjacency,boundaryVelocitiesPrepared=True)
    div,pressure,visc,gradDiv=fusedPairSums(view,config,schemeConfig,adjacency,
        nuScalar*rho0,reference,fluidDiv=fluidDiv)
    if nuVaries:visc=visc*(nu/nuScalar).unsqueeze(-1)
    return div,pressure,visc,gradDiv


class ViscosityShim:
    """Adapter presenting `computeVelocityDiffusion`'s expected
    `schemeConfig.diffusionParams` / `.fluid` surface over ACSPH's config.
    ACSPH has no `diffusionParams` block -- its viscosity is one number derived
    from Eq. (25) -- so rather than bolt a delta-SPH block onto its config just
    to satisfy an accessor, the accessor is satisfied here."""

    class _Params:
        def __init__(self, nu):
            self.inviscid = False
            self.inviscidAlpha = 0.0
            self.viscidNu = nu

    class _Fluid:
        fixedSoundSpeed = 0.0

    def __init__(self, nu):
        self.diffusionParams = self._Params(nu)
        self.fluid = self._Fluid()


def viscosity(view, config, adjacency, nu,preparedViscosity=False):
    """Eq. (25)'s viscous term,
    `nu K sum_j (v_ij . x_ij)/|x_ij|^2 gradW_ij V_j` with `K = 2(dim+2)`.

    Two adaptations of `computeVelocityDiffusion`, both exact rather than
    approximate:

    - it divides by `mean(rho_i, rho_j)` where Eq. (25) does not. Density is
      invariant here, so passing `nu * rho0` compensates exactly.
    - `approachOnly=False` lifts the artificial-viscosity clamp, which is what
      makes this the Monaghan-Gingold velocity Laplacian rather than a
      one-sided half of it (see `wp_viscosityDelta.py`'s docstring).

    `nu` is per-particle where the kernel takes a scalar; the kernel's `nu`
    enters linearly, so scaling the output by `nu_i / nu_mean` afterwards is
    exact for the `nu_i` factor. (`nu_j` does not appear -- Eq. 25 has a single
    `nu`.) The rescale is skipped entirely when `nu` is uniform, which it is
    unless it was derived from a varying `h`."""
    rho0, nuScalar, nuVaries = viscosityScalars(view.densities, nu)
    out = computeVelocityDiffusion(view, config, ViscosityShim(nuScalar * rho0),
                                   adjacency, approachOnly=False,
                                   wall=False if preparedViscosity else None)
    if nuVaries:
        out = out * (nu / nuScalar).unsqueeze(-1)
    return out


VISCOSITY_SCALARS: dict = {}


def viscosityScalars(densities, nu):
    """`(rho0, mean nu, nu non-uniform)` -- three host reads that used to run
    on every RK stage of every pseudo-iteration (~1200 syncs per real step at
    200 pseudo-iterations). `densities` and `nu` are the same tensor objects
    for a whole real step (`workingState` only swaps x/v/p), so the values are
    cached against those objects -- held, so an id can never be recycled."""
    c = VISCOSITY_SCALARS
    if c.get('densities') is densities and c.get('nu') is nu:
        return c['values']
    rho0 = float(densities[0]) if densities.numel() else 1.0
    if isinstance(nu, torch.Tensor):
        values = (rho0, float(nu.mean()), float(nu.std()) > 0.0)
    else:
        values = (rho0, float(nu), False)
    c.update(densities=densities, nu=nu, values=values)
    return values
