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
"""

from warpSPHCore.type_config import index_t, offset_t

import warp as wp
from warp.types import vector, matrix
from typing import Any, Optional, Union
import torch
from warpSPHCore.profiling import record_function
from warpSPHCore import *
from ...configurations.moduleConfigurations.diffusionParameters import DiffusionParameters, StateLimiter, VelocityPairPolicy
from ..reconstruction import limitedPairPhi, pairRiemannStates, reconstructPairIncrements, reconstructPair1D
from ..riemann import riemannStarState
from .chunked import centredQueryRole,godunovInputs
from warpSPHCore.radiusSearch import ChunkedAdjacency

from warpSPHCore.kernels.properties import resolveNormalization
from ._warp_gsph_precise import _pair as _precise_pair,Vec9f,Vec9d,keep_scalar,keep_vector,Vec1d

__all__ = ['computeGodunovWarp']


@wp.func
def godunovStates(
    params: DiffusionParameters, order: wp.int32,
    x_ij: vector(dtype=scalar_t, length=Any), n: vector(dtype=scalar_t, length=Any),  # type: ignore
    hi: scalar_t, hj: scalar_t,
    vel_i: vector(length=Any, dtype=scalar_t), vel_j: vector(length=Any, dtype=scalar_t),  # type: ignore
    rhoi: scalar_t, rhoj: scalar_t, P_i: scalar_t, P_j: scalar_t,
    J_i: matrix(shape=(Any, Any), dtype=scalar_t), referenceVelocityTensor: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    G_i: matrix(shape=(Any, Any), dtype=scalar_t), referenceStateGradients: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    j: wp.int32, kernel_int: wp.int32, dim: wp.int32, gamma: scalar_t,
):
    """`(u_R, u_L, rho_R, rho_L, P_R, P_L)`: the states of the pair's Riemann problem along `n` (right = i, left = j). First order: the particles' own
    values. Second order: extrapolated to the pair midpoint -- `StateLimiter.PairRatio`: the AV_PLAN Phase 3 limiter of the velocity Jacobian ratio and
    the layer-1 `(rho, P)` reconstruction; the others: the 1D limiters of Murante / Iwasaki / Inutsuka on the normal velocity (projected Jacobian)
    and, with `riemannReconstruction`, `rho` and `P` (projected gradients), then the optional first-order shock switch (Inutsuka Eq. 75)."""
    uI = wp.dot(vel_i, n)
    uJ = wp.dot(vel_j, n)
    if order < 2:
        return uI, uJ, rhoi, rhoj, P_i, P_j
    J_j = referenceVelocityTensor[j]
    if params.stateLimiter == wp.static(StateLimiter.PairRatio.value):
        phi = limitedPairPhi(
            x_ij, hi, hj, vel_i, vel_j, J_i, J_j, kernel_int, dim,
            True, True, params.reconstructionEtaCrit, params.reconstructionEtaFold, params.limiterType)
        phi = wp.max(wp.min(phi, scalar_t(1.0)), scalar_t(0.0))
        vR = vel_i - scalar_t(0.5) * phi * matmul(J_i, x_ij)
        vL = vel_j + scalar_t(0.5) * phi * matmul(J_j, x_ij)
        rR, rL, pR_, pL_ = pairRiemannStates(
            params.riemannReconstruction, rhoi, rhoj, P_i, P_j, G_i, referenceStateGradients, j, x_ij, hi, hj,
            kernel_int, dim, params.reconstructionEtaCrit, params.reconstructionEtaFold, params.limiterType)
        use = rR >= scalar_t(0.0)
        return wp.dot(vR, n), wp.dot(vL, n), wp.where(use, rR, rhoi), wp.where(use, rL, rhoj), wp.where(use, pR_, P_i), wp.where(use, pL_, P_j)
    uR, uL = reconstructPairIncrements(params.stateLimiter, uI, uJ, wp.dot(n, matmul(J_i, x_ij)), wp.dot(n, matmul(J_j, x_ij)))
    rhoR = rhoi
    rhoL = rhoj
    PR = P_i
    PL = P_j
    if params.riemannReconstruction:
        G_j = referenceStateGradients[j]
        rhoR, rhoL = reconstructPair1D(params.stateLimiter, rhoi, rhoj, G_i[0], G_j[0], x_ij)
        PR, PL = reconstructPair1D(params.stateLimiter, P_i, P_j, G_i[1], G_j[1], x_ij)
    # first-order states in compressive pairs (a shock surface): C (v_j - v_i) . n > min(c_i, c_j)
    if params.shockSwitchC > scalar_t(0.0):
        ci = wp.sqrt(gamma * P_i / rhoi)
        cj = wp.sqrt(gamma * P_j / rhoj)
        if params.shockSwitchC * (uJ - uI) > wp.min(ci, cj):
            return uI, uJ, rhoi, rhoj, P_i, P_j
    return uR, uL, rhoR, rhoL, PR, PL


@wp.func
def godunov_Func_i(
    i: wp.int32,
    xi: vector(dtype=scalar_t, length=Any), hi: scalar_t, mi: scalar_t, rhoi: scalar_t,  # type: ignore
    referenceState: Any,
    domainState: domainData,
    kernelProperties: kernelState,
    dim: wp.int32,
    beginIndex: offset_t, numIndices: wp.int32, offsetArray: wp.array(dtype=index_t),  # type: ignore
    ki: wp.int32, referenceKinds: wp.array(dtype=wp.int32),  # type: ignore
    vel_i: vector(length=Any, dtype=scalar_t), referenceVelocities: wp.array(dtype=vector(length=Any, dtype=scalar_t)),  # type: ignore
    P_i: scalar_t, referencePressures: wp.array(dtype=scalar_t),  # type: ignore
    J_i: matrix(shape=(Any, Any), dtype=scalar_t), referenceVelocityTensor: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    G_i: matrix(shape=(Any, Any), dtype=scalar_t), referenceStateGradients: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    params: DiffusionParameters, gamma: scalar_t, order: wp.int32,
    vEnergy_i: vector(length=Any, dtype=scalar_t),  # type: ignore
    accelValue: Any, workValue: scalar_t,
):
    acc = zero_like_warp(accelValue)
    work = workValue
    if wp.static(scalar_t==wp.float32 and len(xi)==1):
        query=Vec9f(hi,rhoi,vel_i[0],P_i,J_i[0,0],G_i[0,0],G_i[1,0],vEnergy_i[0],scalar_t(0))
        queryWide=Vec9d(query)
        xiWide=wp.float64(xi[0])
    for neighborIndex in range(numIndices):
        jj = beginIndex + offset_t(neighborIndex)
        j = wp.int32(offsetArray[jj])
        if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
            if not checkDirectionality_j(referenceKinds[j], kernelProperties.operationMode):
                continue
        if i == j:
            continue
        xj, hj, mj, rhoj, kj = getParticle(referenceState, j)
        vel_j = referenceVelocities[j]
        P_j = referencePressures[j]
        x_ij = computeDistanceVec(xi, xj, domainState)
        r = safe_sqrt(wp.dot(x_ij, x_ij))
        n = x_ij / (r + scalar_t(1.0e-14) * hi)

        # Solve in particle i's rest frame: form the sampled difference before
        # projection/reconstruction, and retain the small star-work velocity.
        uR, uL, rhoR, rhoL, PR, PL = godunovStates(
            params, order, x_ij, n, hi, hj, zero_like_warp(vel_i), vel_j - vel_i, rhoi, rhoj, P_i, P_j, J_i, referenceVelocityTensor,
            G_i, referenceStateGradients, j, kernelProperties.kernelFunction, dim, gamma)
        pStar, uStar = riemannStarState(params.riemannSolver, rhoL, uL, PL, rhoR, uR, PR, gamma)

        gradWi = sphKernelGradient(xi, xj, hi, hi, kernelProperties, domainState)
        gradWj = sphKernelGradient(xi, xj, hj, hj, kernelProperties, domainState)
        F = gradWi / (rhoi * rhoi) + gradWj / (rhoj * rhoj)
        pair_acc=-mj*pStar*F
        pair_work=-mj*pStar*(uStar-wp.dot(vEnergy_i,n))*wp.dot(n,F)
        if wp.static(scalar_t==wp.float32 and len(xi)==1):
            if kernelProperties.kernelFunction==35 or kernelProperties.kernelFunction==40:
                jv=scalar_t(0);gr=scalar_t(0);gp=scalar_t(0)
                if order>=2:
                    jv=referenceVelocityTensor[j][0,0]
                    if params.riemannReconstruction:
                        gr=referenceStateGradients[j][0,0];gp=referenceStateGradients[j][1,0]
                reference=Vec9f(hj,rhoj,vel_j[0],P_j,jv,gr,gp,scalar_t(0),mj)
                dx=xiWide-wp.float64(xj[0])
                regular=r>scalar_t(1e-7) and hi>scalar_t(1e-10) and hj>scalar_t(1e-10) and rhoi>scalar_t(1e-10) and rhoj>scalar_t(1e-10) and P_i>scalar_t(1e-10) and P_j>scalar_t(1e-10)
                if domainState.periodicity[0]:
                    winding=wp.round((xi[0]-xj[0]-x_ij[0])/(domainState.domainMax[0]-domainState.domainMin[0]))
                    regular=regular and wp.isfinite(winding) and wp.abs(winding)<=scalar_t(16777216)
                    dx+=wp.float64(winding)*(wp.float64(domainState.domainMin[0])-wp.float64(domainState.domainMax[0]))
                if regular:
                    norm=resolveNormalization(kernelProperties)
                    ca,cw,cc,ce=_precise_pair(query,reference,x_ij[0],gamma,params,order,kernelProperties.kernelFunction,norm,False)
                    sa,sw,sc,se=_precise_pair(queryWide,Vec9d(reference),dx,wp.float64(gamma),params,order,kernelProperties.kernelFunction,wp.float64(norm),True)
                    regular=wp.isfinite(ca) and wp.isfinite(cw) and wp.isfinite(sa) and wp.isfinite(sw) and wp.isfinite(pair_acc[0]) and wp.isfinite(pair_work)
                    regular=regular and cc[0]==sc[0] and cc[3]==sc[3]
                    regular=regular and ((cc[1]^sc[1])&~(ce[2]&se[2]))==0 and ((cc[2]^sc[2])&~(ce[3]&se[3]))==0
                    for c in range(2):regular=regular and ce[c]==se[c]
                    if regular:
                        pair_acc=keep_vector(pair_acc,Vec1d(sa))
                        pair_work=keep_scalar(pair_work,sw)
        acc+=pair_acc
        work+=pair_work
    return acc, work


@wp.func
def godunov_Func_Adjacency(
    i: wp.int32, dim: wp.int32,
    queryState: Any, referenceState: Any,
    domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData, numOffsets: wp.int32,
    kernelProperties: kernelState,
    queryVelocities: wp.array(dtype=vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype=vector(length=Any, dtype=scalar_t)),  # type: ignore
    queryPressures: wp.array(dtype=scalar_t), referencePressures: wp.array(dtype=scalar_t),  # type: ignore
    queryVelocityTensor: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)), referenceVelocityTensor: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    queryStateGradients: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)), referenceStateGradients: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    queryAccelerations: wp.array(dtype=vector(length=Any, dtype=scalar_t)), halfDt: scalar_t,  # type: ignore
    params: DiffusionParameters, gamma: scalar_t, order: wp.int32, rowStart: wp.int32,
    accelValue: Any,
):
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    acc = zero_like_warp(accelValue)
    work = scalar_t(0.0)
    if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
        if not checkDirectionality_i(ki, kernelProperties.operationMode):
            return acc, work
    # Energy velocity relative to particle i's sampled rest frame.
    vEnergy_i = zero_like_warp(queryVelocities[i])
    if params.timeCentredEnergy and halfDt > scalar_t(0.0):
        vEnergy_i = halfDt * queryAccelerations[i]
    J_i = queryVelocityTensor[0]
    G_i = queryStateGradients[0]
    if order >= 2:
        J_i = queryVelocityTensor[i]
        if params.riemannReconstruction:
            G_i = queryStateGradients[i]
    for o in range(numOffsets):
        beginIndex = offset_t(0)
        numIndices = wp.int32(0)
        if useAdjacency:
            beginIndex = adjacencyState.neighborOffsets[i]
            numIndices = adjacencyState.numNeighbors[i]
        else:
            gridBegin, numIndices = checkOffset(
                i, queryState.positions, gridState.numCells, gridState.D,
                o, gridState.cellOffsets, gridState.hashTable, gridState.cellTable,
                domainState.periodicity, gridState.qMin, gridState.qMax, gridState.hCell
            )
            beginIndex = offset_t(gridBegin)
            if beginIndex < 0:
                continue
        a_o, w_o = godunov_Func_i(
            i + rowStart, xi, hi, mi, rhoi, referenceState, domainState, kernelProperties, dim,
            beginIndex, numIndices, adjacencyState.neighborList if useAdjacency else gridState.sortIndex,
            ki, referenceState.kinds,
            queryVelocities[i], referenceVelocities,
            queryPressures[i], referencePressures,
            J_i, referenceVelocityTensor, G_i, referenceStateGradients,
            params, gamma, order, vEnergy_i,
            accelValue, scalar_t(0.0),
        )
        acc += a_o
        work += w_o
    return acc, work


@wp.kernel
def computeGodunov_Kernel(
    queryState: Any, referenceState: Any, domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryVelocities: wp.array(dtype=vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype=vector(length=Any, dtype=scalar_t)),  # type: ignore
    queryPressures: wp.array(dtype=scalar_t), referencePressures: wp.array(dtype=scalar_t),  # type: ignore
    queryVelocityTensor: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)), referenceVelocityTensor: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    queryStateGradients: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)), referenceStateGradients: wp.array(dtype=matrix(shape=(Any, Any), dtype=scalar_t)),  # type: ignore
    queryAccelerations: wp.array(dtype=vector(length=Any, dtype=scalar_t)), halfDt: scalar_t,  # type: ignore
    params: DiffusionParameters, gamma: scalar_t, order: wp.int32, rowStart: wp.int32,
    # outputs
    accel: wp.array(dtype=vector(length=Any, dtype=scalar_t)),  # type: ignore
    dudt: wp.array(dtype=scalar_t),  # type: ignore
):
    i = wp.tid()
    if i >= queryState.positions.shape[0]:
        return
    a, w = godunov_Func_Adjacency(
        i, domainState.dim, queryState, referenceState, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,
        queryVelocities, referenceVelocities, queryPressures, referencePressures,
        queryVelocityTensor, referenceVelocityTensor, queryStateGradients, referenceStateGradients,
        queryAccelerations, halfDt,
        params, gamma, order, rowStart,
        accel[i],
    )
    accel[i] = a
    dudt[i] = w


def _accelDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.positions).dtype


def _scalarDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.densities).dtype


_GODUNOV = OperatorSpec(
    rowChunked=True,
    kernel=computeGodunov_Kernel,
    outputs=(OutputSpec(dtype=_accelDtype, shape=ShapeOf.QUERY),
             OutputSpec(dtype=_scalarDtype, shape=ShapeOf.QUERY)),
    extras=(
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
    ),
)


