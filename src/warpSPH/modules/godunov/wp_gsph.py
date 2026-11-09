"""Simplified Godunov SPH pair rates, one neighbour pass (GODUNOV_SPH_PLAN layer 2).

    F_ij     = grad_i W_ij(h_i) / rho_i^2 + grad_i W_ij(h_j) / rho_j^2
    a_i      = - sum_j m_j p*_ij F_ij
    du_i/dt  = - sum_j m_j p*_ij (u*_ij - u_i) (n_ij . F_ij)

with `n_ij = (x_i - x_j) / |x_i - x_j|` (pointing from j to i), `(p*, u*)` the star state of the one-dimensional Riemann problem along
`n_ij` with the left state j and the right state i (`modules/riemann`), and `u_i = v_i . n_ij`. This is Cha & Whitworth (2003) Eqs. (13)-(14)
(Case 3), Iwasaki & Inutsuka (2011) Eq. (24), Puri & Ramachandran (2014) Eq. (15): the standard SPH `(P_i/rho_i^2 + P_j/rho_j^2)` of the
momentum equation with the pressure replaced by the Riemann star pressure, and no artificial viscosity. The tangential part of the
star velocity drops out of `(v* - v_i) . F` because `F` is parallel to `n`.

Conservation, pair by pair: `p*_ij` and `u*_ij n_ij` are invariant under swapping `i <-> j` (the solvers are mirror-symmetric) and
`F_ji = -F_ij`, so momentum is conserved and the pair's total-energy change `-m_i m_j p* (u*n.F_ij + u*n.F_ji) = 0` vanishes exactly. The
papers' time-centred `v_i + a_i dt/2` (Inutsuka Eq. 67, Puri Eq. 36) is not used: this is an ODE right-hand side, the temporal order is the
integrator's. The piecewise-constant states of the first-order scheme are the particles' own; with `order = 2` they are extrapolated to the
pair midpoint: the velocity with the limited Jacobian reconstruction of AV_PLAN Phase 3, `rho` and `P` with the limited gradients of
GODUNOV_SPH_PLAN layer 1.

This form keeps standard SPH's zeroth-order inconsistency at a density gradient (Cha et al. 2010): for constant `P` it IS the standard SPH
force. It is the cheap baseline; the convolution form of Inutsuka (2002) is the scheme (layer 3).

The neighbour list must cover `max(h_i, h_j)` (the SuperSymmetric Verlet list the compressible schemes build does).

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

__all__ = ['computeGodunovWarp']

if BACKEND == "warp":
    from ._warp_gsph import _GODUNOV
else:
    from .native.nt_godunov import declaration
    _GODUNOV = declaration(1, (
        ExtraSpec("queryVelocities", ExtraKind.TENSOR,RowRole.QUERY),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR,RowRole.REFERENCE),
        ExtraSpec("queryPressures", ExtraKind.TENSOR,RowRole.QUERY),
        ExtraSpec("referencePressures", ExtraKind.TENSOR,RowRole.REFERENCE),
        ExtraSpec("queryVelocityTensor", ExtraKind.TENSOR,lambda ctx,e: RowRole.QUERY if e["order"]>=2 else RowRole.REPLICATED),
        ExtraSpec("referenceVelocityTensor", ExtraKind.TENSOR,lambda ctx,e: RowRole.REFERENCE if e["order"]>=2 else RowRole.REPLICATED),
        ExtraSpec("queryStateGradients", ExtraKind.TENSOR,lambda ctx,e: RowRole.QUERY if e["order"]>=2 and e["params"].riemannReconstruction else RowRole.REPLICATED),
        ExtraSpec("referenceStateGradients", ExtraKind.TENSOR,lambda ctx,e: RowRole.REFERENCE if e["order"]>=2 and e["params"].riemannReconstruction else RowRole.REPLICATED),
        ExtraSpec("queryAccelerations", ExtraKind.TENSOR,centredQueryRole),
        ExtraSpec("halfDt", ExtraKind.SCALAR),
        ExtraSpec("params", ExtraKind.SCALAR),
        ExtraSpec("gamma", ExtraKind.SCALAR),
        ExtraSpec("order", ExtraKind.SCALAR),
        ExtraSpec("rowStart",ExtraKind.SCALAR,RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_gsph
    return getattr(_warp_gsph, name)


def computeGodunovWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    params: DiffusionParameters,
    gamma: float,
    order: int = 1,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None,
    queryVelocityTensor: Optional[torch.Tensor] = None,
    queryStateGradients: Optional[torch.Tensor] = None,
    queryVelocities: Optional[torch.Tensor] = None,
    queryPressures: Optional[torch.Tensor] = None,
    referenceParticles: Optional[ParticleState] = None,
    queryAccelerations: Optional[torch.Tensor] = None,
    halfDt: float = 0.0,
):
    """`(a_i, du_i/dt)` of the simplified Godunov SPH pair. With `params.timeCentredEnergy` the energy rate uses `v_i + halfDt * queryAccelerations`
    (the accelerations of a first call; Inutsuka 2002 Eq. 67). `order` 1: the particles' own states; 2: extrapolated to the pair midpoint with
    the velocity Jacobian `queryVelocityTensor` (required) and, if `params.riemannReconstruction`, the `(rho, P)` gradients
    `queryStateGradients` (required then). `params` supplies `riemannSolver`, `limiterType` and the taper constants (resolved, see
    `resolveReconstructionLimiter`)."""
    referenceParticles = referenceParticles if referenceParticles is not None else queryParticles
    def prepare():
        if isinstance(adjacency,ChunkedAdjacency) and referenceParticles is not queryParticles:
            raise NotImplementedError('Chunked Godunov currently requires self-population inputs.')
        vel = queryVelocities if queryVelocities is not None else queryParticles.velocities
        P = queryPressures if queryPressures is not None else queryParticles.pressures
        dim = queryParticles.positions.shape[1]
        dummyJ = getCachedDummyTensor((1, dim, dim), dtype=queryParticles.positions.dtype, device=queryParticles.positions.device)
        dummyG = getCachedDummyTensor((1, 2, dim), dtype=queryParticles.positions.dtype, device=queryParticles.positions.device)
        if order >= 2:
            if queryVelocityTensor is None:
                raise ValueError('order 2 needs the velocity Jacobian (queryVelocityTensor, see reconstruction.computeVelocityJacobian)')
            if params.riemannReconstruction and queryStateGradients is None:
                raise ValueError('riemannReconstruction needs the (rho, P) gradients (queryStateGradients, see reconstruction.computeStateGradients)')
        # the time-centred energy rate is evaluated in a second pass, with the accelerations of the first (halfDt = 0: the particle's own velocity)
        centred = bool(params.timeCentredEnergy) and halfDt > 0.0
        if centred and queryAccelerations is None:
            raise ValueError('a time-centred energy rate (halfDt > 0) needs the accelerations of a first pass (queryAccelerations)')
        dummyA = getCachedDummyTensor((1, dim), dtype=queryParticles.positions.dtype, device=queryParticles.positions.device)
        accs = queryAccelerations if centred else dummyA
        J = queryVelocityTensor if order >= 2 else dummyJ
        G = queryStateGradients if (order >= 2 and params.riemannReconstruction) else dummyG
        return vel,P,J,G,accs
    vel,P,J,G,accs=godunovInputs(adjacency,prepare)
    with record_function("warpSPH[computeGodunov]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=referenceParticles,
            corrections=Corrections(volumes=(None, None), crk=None, gradH=None, renorm=None),
        )
        from ...native import backend
        selected = _GODUNOV
        if backend() == 'native':
            from .native.nt_godunov import native_spec
            selected = native_spec(selected, 1)
        return launchOperator(
            selected, ctx,
            queryVelocities=vel, referenceVelocities=vel,
            queryPressures=P, referencePressures=P,
            queryVelocityTensor=J, referenceVelocityTensor=J,
            queryStateGradients=G, referenceStateGradients=G,
            queryAccelerations=accs, halfDt=scalar_t(halfDt),
            params=params, gamma=scalar_t(gamma), order=order, rowStart=0,
        )
