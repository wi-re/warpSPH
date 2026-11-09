"""Godunov SPH of Inutsuka (2002), the kernel-convolution form with a Gaussian kernel (GODUNOV_SPH_PLAN layer 3).

Derivation (Inutsuka 2002 §2-3, Murante et al. 2011 §2-3 and App. A): convolve the momentum and energy equations with the kernel, integrate by parts and
use `1 = sum_j m_j W(x - x_j)/rho(x)`:

    a_i      = - sum_j m_j p*_ij  sum_{h in {h_i, h_j}} V_ij^2(h) grad_i W(x_ij, sqrt2 h)
    du_i/dt  = - sum_j m_j p*_ij (u*_ij - u_i)  n_ij . sum_h V_ij^2(h) grad_i W(x_ij, sqrt2 h)

with the Gaussian `W(x, H) = (pi H^2)^(-d/2) exp(-|x|^2 / H^2)`, so that `int W(x - x_i, h) W(x - x_j, h) dx = W(x_ij, sqrt2 h)`, `V_ij^2(h)` the factor
that `1/rho^2(x)`, interpolated along the pair axis, contributes:

    V(t) = A t^3 + B t^2 + C t + D        (cubic Hermite through V_i, V_j and the axis derivatives V'_i, V'_j at t = +-s_ij/2; Eq. 60-61;
                                           linear, A = B = 0, when `V'_i V'_j < 0` or if asked for)
    V_ij^2(h) = E[V(t)^2],  t ~ N(0, h^2/4)  = 15/64 h^6 A^2 + 3/16 h^4 (2AC + B^2) + 1/4 h^2 (2BD + C^2) + D^2          (Eq. 52 / 64)
    s*_ij(h)  = E[t V(t)^2] / E[V(t)^2]      = (15/32 h^6 AB + 3/8 h^4 (AD + BC) + 1/2 h^2 CD) / V_ij^2(h)                  (Eq. 57 / 65)

(`s*` is where the linearly interpolated field takes the `V^2 W W`-weighted mean value: the interface at which the Riemann problem is solved; the
two smoothing lengths' values are averaged, antisymmetric under `i <-> j`.) The momentum is conserved because `p*_ij` is symmetric and the
bracket is antisymmetric (`K_ij` below is symmetric, `x_ij` is not); the pair's total energy is conserved exactly as in `wp_gsph.py`.

`h` is the Gaussian's smoothing length: `support / 3` (the Gaussian truncated at 3h holds as many neighbours as the compact kernel's support, Murante
et al. 2011 §3.1); every Gaussian is cut at `3 sqrt2 h`, so the neighbour list has to reach `sqrt2 * max(support)`. The density is Murante's symmetrised
sum (Eq. 15) `rho_i = sum_j m_j [W(x_ij, sqrt2 h_i) + W(x_ij, sqrt2 h_j)] / 2` (an even function of the pair, removing the SPH density asymmetry that
Cha et al. 2010 blame for the spurious force), and `grad rho_i` the same sum of gradients: V and V' come from these.

No time-centring (`xdot*_i = v_i + a_i dt/2`) and no `C dt/2` evolution of the states: the right-hand side is an ODE system for the integrator.

Native declarations are independent of the optional Warp reference owners.
"""
from __future__ import annotations
from typing import Any, Optional, Union
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from .chunked import centredQueryRole, godunovInputs
from ...configurations.moduleConfigurations.diffusionParameters import DiffusionParameters, StateLimiter, VelocityPairPolicy
from warpSPHCore.radiusSearch import ChunkedAdjacency
if BACKEND == 'native':
    # Warp host scalar constructors preserve the input value until arithmetic.
    scalar_t = float

__all__ = ['computeGaussianDensityWarp', 'computeInutsukaWarp', 'inutsukaVolumes']

_SQRT2 = 1.4142135623730951

if BACKEND == "warp":
    from ._warp_inutsuka import _GAUSS_DENSITY, _INUTSUKA
else:
    from .native.nt_godunov import declaration
    _GAUSS_DENSITY = declaration(0, (ExtraSpec("widthFactor", ExtraKind.SCALAR), ExtraSpec("queryH", ExtraKind.TENSOR,RowRole.QUERY), ExtraSpec("referenceH", ExtraKind.TENSOR,RowRole.REFERENCE)))
    _INUTSUKA = declaration(2, (
        ExtraSpec("queryVelocities", ExtraKind.TENSOR,RowRole.QUERY),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR,RowRole.REFERENCE),
        ExtraSpec("queryPressures", ExtraKind.TENSOR,RowRole.QUERY),
        ExtraSpec("referencePressures", ExtraKind.TENSOR,RowRole.REFERENCE),
        ExtraSpec("queryGradRho", ExtraKind.TENSOR,RowRole.QUERY),
        ExtraSpec("referenceGradRho", ExtraKind.TENSOR,RowRole.REFERENCE),
        ExtraSpec("queryGaussianH", ExtraKind.TENSOR,RowRole.QUERY),
        ExtraSpec("referenceGaussianH", ExtraKind.TENSOR,RowRole.REFERENCE),
        ExtraSpec("queryVelocityTensor", ExtraKind.TENSOR,lambda ctx,e: RowRole.QUERY if e["order"]>=2 else RowRole.REPLICATED),
        ExtraSpec("referenceVelocityTensor", ExtraKind.TENSOR,lambda ctx,e: RowRole.REFERENCE if e["order"]>=2 else RowRole.REPLICATED),
        ExtraSpec("queryStateGradients", ExtraKind.TENSOR,lambda ctx,e: RowRole.QUERY if e["order"]>=2 else RowRole.REPLICATED),
        ExtraSpec("referenceStateGradients", ExtraKind.TENSOR,lambda ctx,e: RowRole.REFERENCE if e["order"]>=2 else RowRole.REPLICATED),
        ExtraSpec("queryAccelerations", ExtraKind.TENSOR,centredQueryRole),
        ExtraSpec("halfDt", ExtraKind.SCALAR),
        ExtraSpec("params", ExtraKind.SCALAR),
        ExtraSpec("gamma", ExtraKind.SCALAR),
        ExtraSpec("order", ExtraKind.SCALAR),
        ExtraSpec("cubic", ExtraKind.SCALAR),
        ExtraSpec("rowStart",ExtraKind.SCALAR,RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_inutsuka
    return getattr(_warp_inutsuka, name)


def computeGaussianDensityWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None,
    widthFactor: float = _SQRT2,
    gaussianH: Optional[torch.Tensor] = None,
):
    """`(grad rho_i, rho_i)`: Murante's symmetrised Gaussian density and its gradient (see the module docstring). `gaussianH` (default `supports / 3`) is the Gaussian's `h`; the
    density's Gaussians are `widthFactor * h` wide (`sqrt2`: Murante Eq. 15; 1: the plain sum `sum m W(x_ij, h)` under which Inutsuka's identity is exact)."""
    with record_function("warpSPH[computeGaussianDensity]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=queryParticles,
            corrections=Corrections(volumes=(None, None), crk=None, gradH=None, renorm=None),
        )
        hG = godunovInputs(adjacency,lambda:gaussianH if gaussianH is not None else queryParticles.supports / 3.0)
        from ...native import backend
        selected = _GAUSS_DENSITY
        if backend() == 'native':
            from .native.nt_godunov import native_spec
            selected = native_spec(selected, 0)
        return launchOperator(selected, ctx, widthFactor=scalar_t(widthFactor), queryH=hG, referenceH=hG)


def computeInutsukaWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    params: DiffusionParameters,
    gamma: float,
    gradRho: torch.Tensor,
    order: int = 2,
    cubic: bool = True,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None,
    queryVelocityTensor: Optional[torch.Tensor] = None,
    queryStateGradients: Optional[torch.Tensor] = None,
    queryVelocities: Optional[torch.Tensor] = None,
    queryPressures: Optional[torch.Tensor] = None,
    queryAccelerations: Optional[torch.Tensor] = None,
    halfDt: float = 0.0,
    gaussianH: Optional[torch.Tensor] = None,
):
    """`(a_i, du_i/dt)` of Inutsuka's GSPH (with `params.timeCentredEnergy`: the energy rate at `v_i + halfDt * queryAccelerations`). `queryParticles.densities` must be the Gaussian density and `gradRho` its gradient
    (`computeGaussianDensityWarp`); the particles' `supports` are the compact kernel's, the Gaussian's `h` is `supports / 3`. Order 2 needs the velocity
    Jacobian and the `(rho, P)` gradients (`G[:, 0]` is replaced by `gradRho`: the density gradient of the same Gaussian sum) and uses `params.stateLimiter`
    (not `PairRatio`) with the states evaluated at the interface `s*`."""
    def prepare():
        vel = queryVelocities if queryVelocities is not None else queryParticles.velocities
        P = queryPressures if queryPressures is not None else queryParticles.pressures
        dim = queryParticles.positions.shape[1]
        dummyJ = getCachedDummyTensor((1, dim, dim), dtype=queryParticles.positions.dtype, device=queryParticles.positions.device)
        dummyG = getCachedDummyTensor((1, 2, dim), dtype=queryParticles.positions.dtype, device=queryParticles.positions.device)
        if order >= 2:
            if queryVelocityTensor is None or queryStateGradients is None:
                raise ValueError('order 2 needs the velocity Jacobian and the (rho, P) gradients')
            if params.stateLimiter == StateLimiter.PairRatio.value:
                raise ValueError('the Inutsuka scheme limits its states with a 1D limiter (StateLimiter other than PairRatio)')
            G = queryStateGradients.clone()
            G[:, 0] = gradRho
        else:
            G = dummyG
        # the time-centred energy rate is evaluated in a second pass, with the accelerations of the first (halfDt = 0: the particle's own velocity)
        centred = bool(params.timeCentredEnergy) and halfDt > 0.0
        if centred and queryAccelerations is None:
            raise ValueError('a time-centred energy rate (halfDt > 0) needs the accelerations of a first pass (queryAccelerations)')
        dummyA = getCachedDummyTensor((1, dim), dtype=queryParticles.positions.dtype, device=queryParticles.positions.device)
        accs = queryAccelerations if centred else dummyA
        J = queryVelocityTensor if order >= 2 else dummyJ
        hG = gaussianH if gaussianH is not None else queryParticles.supports / 3.0
        return vel,P,J,G,accs,hG
    vel,P,J,G,accs,hG=godunovInputs(adjacency,prepare)
    with record_function("warpSPH[computeInutsuka]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=queryParticles,
            corrections=Corrections(volumes=(None, None), crk=None, gradH=None, renorm=None),
        )
        from ...native import backend
        selected = _INUTSUKA
        if backend() == 'native':
            from .native.nt_godunov import native_spec
            selected = native_spec(selected, 2)
        return launchOperator(
            selected, ctx,
            queryVelocities=vel, referenceVelocities=vel,
            queryPressures=P, referencePressures=P,
            queryGradRho=gradRho, referenceGradRho=gradRho,
            queryGaussianH=hG, referenceGaussianH=hG,
            queryVelocityTensor=J, referenceVelocityTensor=J,
            queryStateGradients=G, referenceStateGradients=G,
            queryAccelerations=accs, halfDt=scalar_t(halfDt),
            params=params, gamma=scalar_t(gamma), order=order, cubic=cubic, rowStart=0,
        )
