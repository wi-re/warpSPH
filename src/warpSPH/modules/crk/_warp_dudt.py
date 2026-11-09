"""CRKSPH internal-energy rate (dudt).

Computes the rate of change of specific internal energy from the CRK
pressure/pseudo-viscosity terms, deliberately kept algebraically parallel to
`accel.py` (same velocity-gradient reconstruction, same van Leer/eta
limiters, same one-sided kernel gradients) so the energy and momentum updates
stay mutually consistent -- comments in the kernel gradient calls flag where
this must match `accel.py`.

This is the interim thermal predictor. Default viscous work uses the mean
of Q_i and Q_j; `oneSidedWork` selects the neighbour Q_j of paper Eq.78 and
native Spheral. Both shares balance the instantaneous force pair power, but
neither provides exact finite-step conservation by itself. Final compatible
work is computed separately in `compSPH/pairWork.py` or the opt-in controls.
"""

from warpSPHCore.type_config import index_t, offset_t

import warp as wp
from warp.types import vector, matrix
from typing import Any
import torch
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from typing import Optional, Union, Tuple
from warpSPHCore import *

from ..dissipation import DiffusionParameters, computeFrontiereQ
from ...configurations.crkSPH import CRKViscosity

from ..reconstruction import limitedPairPhi, linearPairVelocity
from ..reconstruction.pairVelocity import monotoneNormalJump

__all__ = ['computeCrkSPHdudtWarp']

@wp.func
def computeCrkSPHdudt_Func_i(
    # General Shape Parameters and indices
    i : wp.int32,  dim: wp.int32, 

    # SPH properties for the query set (indexed by i)
    xi: vector(dtype = scalar_t, length=Any), hi: scalar_t, mi: scalar_t, rhoi: scalar_t, # type: ignore

    # SPH properties for the reference set (indexed by j in the neighbor loop)
    referenceState: Any, # particleDataSoA with the exact type based on the dimensionality, e.g., particleDataSoA_2 for 2D, particleDataSoA_3 for 3D, etc.
    correctionData: Any, # correctionData_1 or correctionData_2 or correctionData_3, containing all the optional correction terms and their usage flags

    # Domain and kernel parameters
    # periodicity : wp.array(dtype = wp.bool), domainMin : wp.array(dtype = scalar_t), domainMax : wp.array(dtype = scalar_t), # type: ignore
    domainState: domainData,
    kernelProperties: kernelState,
    
    # Operation specific parameters
     # type: ignore
            
    beginIndex: offset_t, # type: ignore
    numIndices: wp.int32, # type: ignore
    offsetArray: wp.array(dtype = index_t), # type: ignore

    # Operation Mode for masking certain kinds of interactions, e.g. for directional operations
    ki : wp.int32, referenceKinds : wp.array(dtype = wp.int32), # type: ignore

    # Optional Correction Terms:
    # Gradient renormalization matrices for each query point, used for correcting the kernel gradient based on the local particle distribution.
    useGradientRenormalization: wp.bool, Li: matrix(shape=(Any, Any), dtype=scalar_t), # type: ignore
    # Grad-h correction terms for each query and reference point, used for correcting the kernel gradient based on the local particle distribution and smoothing length variations.
    useGradHTerms: wp.bool, omega_i: scalar_t, # type: ignore
    # Whether to use actual volume (mass/density) or apparent volume for the gradient computation, and the corresponding volumes if needed.
    useVolume: bool, Vi: scalar_t, # type: ignore
    # Whether to use CRK kernel correction for the computation, and the corresponding correction terms if needed.
    useCRK: bool, Ai: scalar_t, Bi: vector(length=Any, dtype=scalar_t), gradAi: vector(length=Any, dtype=scalar_t), gradBi: matrix(shape=(Any, Any), dtype=scalar_t), # type: ignore
    
    vel_i: vector(length=Any, dtype=scalar_t), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    u_i: scalar_t, referenceEnergies: wp.array(dtype = scalar_t), # type: ignore

    individual_cs: wp.bool, cs_i: scalar_t, referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, alpha_i: scalar_t, referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, P_i: scalar_t, referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,
    crkViscosityParams: CRKViscosity,

    gradV_i: matrix(shape=(Any, Any), dtype=scalar_t), referenceVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)),# type: ignore


    # Dummy value to allow allocation
):
    pressureTerm_i = P_i / (rhoi*rhoi )/ (omega_i if useGradHTerms else scalar_t(1.0))

    # Initialize the output value
    out = scalar_t(0.0)
    # # Loop over neighbors to compute the gradient contribution from each neighbor    
    for neighborIndex in range(numIndices):
        jj = beginIndex + offset_t(neighborIndex)
        j  = wp.int32(offsetArray[jj])
        if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
            if not checkDirectionality_j(referenceKinds[j], kernelProperties.operationMode):
                continue
        ##########################################################
        #   The core particle-particle interaction starts here   #
        ##########################################################
        
        xj, hj, mj, rhoj, kj = getParticle(referenceState, j)
        vel_j = referenceVelocities[j]
        u_j = referenceEnergies[j]

        _, Vj = getVolume_j(correctionData, j)
        P_j = access_optional(referencePressures, j, explicitPressure, scalar_t(0.0))
        cs_j = access_optional(referenceCs, j, individual_cs, viscosityParams.c_s)

        gradV_j = referenceVelocityTensor[j]
        x_ij = computeDistanceVec(xi, xj, domainState)
        r_ij = safe_sqrt(wp.dot(x_ij, x_ij))

        # CRKSPH's limited midpoint reconstruction (`modules/reconstruction`, AV_PLAN Phase 3): phi_ij from the van Leer
        # limiter times the close-pair taper, unless forced off (raw velocities) or on (unlimited linear). With
        # x_ij = x_i - x_j: v_dot_i = v_i - phi/2 J_i x_ij, v_dot_j = v_j + phi/2 J_j x_ij (garciasenz2026 Eqs. 11-12)
        phi_ij = limitedPairPhi(
            x_ij, hi, hj, vel_i, vel_j, gradV_i, gradV_j,
            kernelProperties.kernelFunction, dim,
            crkViscosityParams.enableVanLeerLimiter, crkViscosityParams.enableCRKLimiter,
            crkViscosityParams.eta_crit, crkViscosityParams.eta_fold, crkViscosityParams.limiterType)
        if crkViscosityParams.forceVanLeerOff:
            phi_ij = scalar_t(0.0)
        if crkViscosityParams.forceVanLeerOn:
            phi_ij = scalar_t(1.0)
        phi_ij = wp.max(wp.min(phi_ij, scalar_t(1.0)), scalar_t(0.0)) # Ensure phi is between 0 and 1
        vij_dot = linearPairVelocity(vel_i, vel_j, gradV_i, gradV_j, x_ij, phi_ij)
        if crkViscosityParams.monotonePairVelocity:
            vij_dot = monotoneNormalJump(vel_i-vel_j, vij_dot, x_ij)

        gradw_i = computeKernelGradientCRK(
            xi, xj, 
            hj, hj, # forces scatter
            kernelProperties, domainState,    
            True, Ai, Bi, gradAi, gradBi  # useCRK=True: must match accel.py gradient
        )
        if useGradientRenormalization:
            gradw_i = matmul(Li, gradw_i)

        _, Aj, Bj, gradAj, gradBj = getCRK_j(correctionData, j)
        gradw_j = computeKernelGradientCRK(
            xj, xi,
            hi, hi, #forces gather
            kernelProperties, domainState,    
            True, Aj, Bj, gradAj, gradBj  # useCRK=True: must match accel.py gradient
        )
        if useGradientRenormalization:
            gradw_j = matmul(Li, gradw_j)

        # Frontiere et al. (2017) Eq. (69) one-sided viscous pressures Q_i, Q_j of the reconstructed pair velocity;
        # the formula (mu with the particle's own h, eps^2 = 1e-2, min(0, .), switched alpha / BetaMode) lives once in the
        # `Frontiere2017` term of `modules/dissipation/pi/terms.py`
        alpha_j = access_optional(referenceAlphas, j, viscositySwitch, scalar_t(1.0))
        Q_i = computeFrontiereQ(xi, xj, hi, hj, rhoi, rhoj, vij_dot, domainState, kernelProperties.kernelFunction,
                                cs_i, cs_j, alpha_i, alpha_j, viscosityParams, False, crkViscosityParams.viscosityKernelScale)
        Q_j = computeFrontiereQ(xi, xj, hi, hj, rhoi, rhoj, vij_dot, domainState, kernelProperties.kernelFunction,
                                cs_i, cs_j, alpha_i, alpha_j, viscosityParams, True, crkViscosityParams.viscosityKernelScale)

        # gradw_ij = 0.5*(gradw_i - gradw_j) mirrors accel.py's 0.5*(gradw_i + (-gradw_j))
        # same deltagrad as the force — required for energy-momentum consistency
        gradw_ij = scalar_t(0.5) * (gradw_i - gradw_j)

        # omegaj = referenceOmegas[j] if useGradHTerms else scalar_t(1.0)
        # pressureTerm_j = Pj / (rhoj*rhoj) / omegaj
        
        mu_ij = scalar_t(1.0)

        # note that the term here should be multiplied with rho_i if it was a gradient operation
        # however, because we are computing the pressure force this cancel out with the division by rho_i in the pressure term, so we do not include it here
        # we do need to include the minus sign because the pressure force is -P gradW


        u_ij = vel_i - vel_j
        dot = wp.dot(u_ij, gradw_ij)
        dot_ij = wp.dot(u_ij, gradw_i)
        dot_ji = wp.dot(u_ij, gradw_j)

        rho_bar = scalar_t(0.5) * (rhoi + rhoj)
        Pi = P_i
        Pj = P_j
        # Q_i = pi_i * rho_bar / rhoj * rhoi
        # Q_j = pi_j * rho_bar

        pairWeight = Vi * Vj
        if crkViscosityParams.meanVolumeWeights:
            pairWeight = scalar_t(0.25) * (Vi + Vj) * (Vi + Vj)
        pTerm = Pj * dot * pairWeight / mi
        vTerm = scalar_t(1.0/2.0) * (Q_i + Q_j) * mu_ij * dot * pairWeight / mi
        if crkViscosityParams.oneSidedWork:
            vTerm = Q_j * mu_ij * dot * pairWeight / mi

        # apparentVolume = mj/rhoj
        # pTerm = - apparentVolume * pressureTerm_i * rhoj * dot
        # vTerm = -0.5 * apparentVolume * pi_i * mu_ij * dot
        out += pTerm + vTerm
    return out



@wp.func
def computeCrkSPHdudt_Func_Adjacency(
    i : wp.int32, dim: wp.int32, lane: wp.int32, lanes: wp.int32, 

    queryState: Any, # particleDataSoA with the exact type based on the dimensionality, e.g., particleDataSoA_2 for 2D, particleDataSoA_3 for 3D, etc.
    referenceState: Any, # particleDataSoA with the exact type based on the dimensionality, e.g., particleDataSoA_2 for 2D, particleDataSoA_3 for 3D, etc.
    correctionData: Any, # correctionData_1 or correctionData_2 or correctionData_3, containing all the optional correction terms and their usage flags

    domainState: domainData,
    useAdjacency: wp.bool,
    adjacencyState: adjacencyData,
    gridState: gridData,
    numOffsets: wp.int32,

    kernelProperties: kernelState, 
    
    queryVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    queryEnergies: wp.array(dtype = scalar_t), referenceEnergies: wp.array(dtype = scalar_t), # type: ignore
    individual_cs: wp.bool, queryCs: wp.array(dtype = scalar_t), referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, queryAlphas: wp.array(dtype = scalar_t), referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,
    crkViscosityParams: CRKViscosity,

    queryVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), referenceVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)),# type: ignore
    dudt: wp.array(dtype = Any), # type: ignore
):
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
        if not checkDirectionality_i(ki, kernelProperties.operationMode):
            return zero_like_warp(dudt[i])

    useGradientRenormalization, Li = getL_i(correctionData, i)
    useGradHTerms, omega_i = getGradH_i(correctionData, i)
    useVolume, Vi = getVolume_i(correctionData, i)
    useCRK, Ai, Bi, gradA_i, gradB_i = getCRK_i(correctionData, i)
    vel_i = queryVelocities[i]

    cs_i = access_optional(queryCs, i, individual_cs, viscosityParams.c_s)
    alpha_i = queryAlphas[i] if viscositySwitch else scalar_t(1.0)
    u_i = queryEnergies[i]
    P_i = access_optional(queryPressures, i, explicitPressure, scalar_t(0.0))
    gradV_i = queryVelocityTensor[i]

    out = zero_like_warp(dudt)
    for o in range(numOffsets):
        # grid traversal: lanes take whole cells round-robin (no-op for lanes == 1)
        if not useAdjacency and (o % lanes) != lane:
            continue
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
        
        beginIndex, numIndices = laneSlice(beginIndex, numIndices, lane, lanes, useAdjacency)
        out += computeCrkSPHdudt_Func_i(
            i, dim, 
            xi, hi, mi, rhoi,
            referenceState, correctionData, domainState,
            kernelProperties,

            beginIndex, numIndices, adjacencyState.neighborList if useAdjacency else gridState.sortIndex,
            ki, referenceState.kinds,

            useGradientRenormalization, Li,
            useGradHTerms, omega_i,
            useVolume, Vi ,
            useCRK, Ai, Bi, gradA_i, gradB_i,
            vel_i, referenceVelocities,
            u_i, referenceEnergies,
            individual_cs, cs_i, referenceCs,
            viscositySwitch, alpha_i, referenceAlphas,
            explicitPressure, P_i, referencePressures,
            viscosityParams,
            crkViscosityParams,
            gradV_i, referenceVelocityTensor,
        )
    return out



@wp.kernel
def computeCrkSPHdudt_Kernel(
    queryState: Any,
    referenceState: Any,
    domainState: domainData,

    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    queryEnergies: wp.array(dtype = scalar_t), referenceEnergies: wp.array(dtype = scalar_t), # type: ignore
    individual_cs: wp.bool, queryCs: wp.array(dtype = scalar_t), referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, queryAlphas: wp.array(dtype = scalar_t), referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,
    crkViscosityParams: CRKViscosity,

    queryVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), referenceVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)),# type: ignore
    # The last parameter is always the output array and should not be changed
    out_dudt : wp.array(dtype = Any), # type: ignore
):
    i = wp.tid()
    numParticles = queryState.positions.shape[0]
    if i >= numParticles:
        return

    out_dudt[i] = computeCrkSPHdudt_Func_Adjacency(
        i, domainState.dim, 0, 1,
        queryState, referenceState, correctionData, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,  #queryKinds, referenceKinds,
        # The parameters above are default parameters and shold not be changed
        queryVelocities, referenceVelocities,
        queryEnergies, referenceEnergies,
        individual_cs, queryCs, referenceCs,
        viscositySwitch, queryAlphas, referenceAlphas,
        explicitPressure, queryPressures, referencePressures,
        viscosityParams,
        crkViscosityParams,
        queryVelocityTensor, referenceVelocityTensor,
        out_dudt
    )

@wp.kernel
def computeCrkSPHdudt_KernelTiled(
    queryState: Any,
    referenceState: Any,
    domainState: domainData,

    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    queryEnergies: wp.array(dtype = scalar_t), referenceEnergies: wp.array(dtype = scalar_t), # type: ignore
    individual_cs: wp.bool, queryCs: wp.array(dtype = scalar_t), referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, queryAlphas: wp.array(dtype = scalar_t), referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,
    crkViscosityParams: CRKViscosity,

    queryVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), referenceVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)),# type: ignore
    # The last parameter is always the output array and should not be changed
    out_dudt : wp.array(dtype = Any), # type: ignore
):
    # Multi-lane variant of computeCrkSPHdudt_Kernel (warpSPHCore autograd/lanes.py):
    # launched dim=[N, lanes]; each lane walks a slice of i's neighbours.

    i, lane = wp.tid()
    partial = computeCrkSPHdudt_Func_Adjacency(
        i, domainState.dim, lane, wp.block_dim(),
        queryState, referenceState, correctionData, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,
        queryVelocities, referenceVelocities,
        queryEnergies, referenceEnergies,
        individual_cs, queryCs, referenceCs,
        viscositySwitch, queryAlphas, referenceAlphas,
        explicitPressure, queryPressures, referencePressures,
        viscosityParams,
        crkViscosityParams,
        queryVelocityTensor, referenceVelocityTensor,
        out_dudt
    )
    total = laneSum(partial)
    if lane == 0:
        out_dudt[i] = total


def _crkDudtDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.densities).dtype


_CRK_DUDT = OperatorSpec(
    kernel=computeCrkSPHdudt_Kernel,
    tiledKernel=computeCrkSPHdudt_KernelTiled,
    outputs=(OutputSpec(dtype=_crkDudtDtype, shape=ShapeOf.QUERY),),
    extras=(
        ExtraSpec("queryVelocities", ExtraKind.TENSOR),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR),
        ExtraSpec("queryEnergies", ExtraKind.TENSOR),
        ExtraSpec("referenceEnergies", ExtraKind.TENSOR),
        ExtraSpec("individualCs", ExtraKind.SCALAR),
        ExtraSpec("queryCs", ExtraKind.TENSOR),
        ExtraSpec("referenceCs", ExtraKind.TENSOR),
        ExtraSpec("viscositySwitch", ExtraKind.SCALAR),
        ExtraSpec("queryAlphas", ExtraKind.TENSOR),
        ExtraSpec("referenceAlphas", ExtraKind.TENSOR),
        ExtraSpec("explicitPressure", ExtraKind.SCALAR),
        ExtraSpec("queryPressures", ExtraKind.TENSOR),
        ExtraSpec("referencePressures", ExtraKind.TENSOR),
        ExtraSpec("conductivityParams", ExtraKind.SCALAR),
        ExtraSpec("crkViscosityParams", ExtraKind.SCALAR),
        ExtraSpec("queryVelocityTensor", ExtraKind.TENSOR),
        ExtraSpec("referenceVelocityTensor", ExtraKind.TENSOR),
    ),
)


