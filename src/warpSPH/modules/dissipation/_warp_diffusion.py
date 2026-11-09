"""SPH momentum-viscosity acceleration: builds the artificial-viscosity
Pi_ij term via `dissipation.pi.computePi_pair` (`thermalConductivity=False`) on the pair velocity of
`viscosityParams.velocityPairPolicy` (raw, or reconstructed -- `modules/reconstruction`)
and combines it with the kernel gradient to form the per-particle viscous
acceleration contribution, using the same query/reference neighbor loop and
gradient-renormalization/CRK/grad-h correction pattern as the other
`modules/` operators.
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
from warpSPHCore.autograd import RowRole
from ..reconstruction.gradient import needsJacobian, needsBalsara, needsStateGradients

from .pi import computePi_pair
from ..reconstruction import rawPairVelocity, reconstructPairVelocity, pairRiemannStates, velocityTensorArguments, stateGradientArguments
from ...configurations.moduleConfigurations.diffusionParameters import DiffusionParameters, VelocityPairPolicy, ViscosityTerms

__all__ = ['computeViscosityWarp']

@wp.func
def computeViscosity_Func_i(
    # General Shape Parameters and indices
    i : wp.int32,  dim: wp.int32, 

    # SPH properties for the query set (indexed by i)
    xi: vector(dtype = scalar_t, length=Any), hi: scalar_t, mi: scalar_t, rhoi: scalar_t, # type: ignore

    # SPH properties for the reference set (indexed by j in the neighbor loop)
    referenceState: Any, # particleDataSoA with the exact type based on the dimensionality, e.g., particleDataSoA_2 for 2D, particleDataSoA_3 for 3D, etc.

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
    useGradHTerms: wp.bool, Viscosity_i: scalar_t, referenceViscositys: wp.array(dtype = scalar_t),  # type: ignore
    # Whether to use actual volume (mass/density) or apparent volume for the gradient computation, and the corresponding volumes if needed.
    useVolume: bool, Vi: scalar_t, referenceVolumes: wp.array(dtype = scalar_t), # type: ignore
    # Whether to use CRK kernel correction for the computation, and the corresponding correction terms if needed.
    useCRK: bool, Ai: scalar_t, Bi: vector(length=Any, dtype=scalar_t), gradAi: vector(length=Any, dtype=scalar_t), gradBi: matrix(shape=(Any, Any), dtype=scalar_t), # type: ignore
    
    vel_i: vector(length=Any, dtype=scalar_t), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore

    individual_cs: wp.bool, cs_i: scalar_t, referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, alpha_i: scalar_t, referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, P_i: scalar_t, referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,
    # velocity Jacobians for a reconstructing `velocityPairPolicy` and the Balsara factors for `BalsaraLimited` /
    # `balsaraPairLimiter` (one-element placeholders when not read)
    J_i: matrix(shape=(Any, Any), dtype=scalar_t), referenceVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), # type: ignore
    B_i: scalar_t, referenceBalsara: wp.array(dtype = scalar_t), # type: ignore
    # the (rho, P) gradients, a (2, dim) matrix per particle, for `riemannReconstruction` (one-element placeholder otherwise)
    G_i: matrix(shape=(Any, Any), dtype=scalar_t), referenceStateGradients: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), # type: ignore

    # Dummy value to allow allocation
    outputValue: Any, # type: ignore
):
    # Initialize the output value
    out     = zero_like_warp(outputValue)
    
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

        apparentVolume = access_optional(referenceVolumes,j, useVolume, mj / rhoj)

        x_ij = computeDistanceVec(xi, xj, domainState)
        r_ij = safe_sqrt(wp.dot(x_ij, x_ij))
        # the pair velocity the viscosity sees (AV_PLAN Phase 3): raw, or reconstructed to the pair midpoint; both
        # the Pi term and the mu factor below take it
        B_j = scalar_t(0.0)
        if viscosityParams.velocityPairPolicy == wp.static(VelocityPairPolicy.BalsaraLimited.value) or viscosityParams.balsaraPairLimiter:
            B_j = referenceBalsara[j]
        u_ij = rawPairVelocity(vel_i, vel_j)
        if viscosityParams.velocityPairPolicy != wp.static(VelocityPairPolicy.Raw.value):
            u_ij = reconstructPairVelocity(
                viscosityParams.velocityPairPolicy, vel_i, vel_j, J_i, referenceVelocityTensor[j], x_ij, hi, hj,
                kernelProperties.kernelFunction, dim,
                viscosityParams.reconstructionEtaCrit, viscosityParams.reconstructionEtaFold,
                B_i, B_j, viscosityParams.reconstructionBalsaraPower, viscosityParams.limiterType)

        # GODUNOV_SPH_PLAN layer 1: the left / right density and pressure of the Riemann dissipation term, extrapolated to the
        # pair midpoint with the limited gradients (negative = not reconstructed)
        rhoRec_i, rhoRec_j, PRec_i, PRec_j = pairRiemannStates(
            viscosityParams.riemannReconstruction and viscosityParams.viscosityTerm == wp.static(ViscosityTerms.RiemannDissipation.value),
            rhoi, rhoj, P_i, access_optional(referencePressures, j, explicitPressure, scalar_t(0.0)),
            G_i, referenceStateGradients, j, x_ij, hi, hj, kernelProperties.kernelFunction, dim,
            viscosityParams.reconstructionEtaCrit, viscosityParams.reconstructionEtaFold, viscosityParams.limiterType)

        pi = computePi_pair(
            xi, xj, 
            hi, hj,
            mi, mj,
            rhoi, rhoj,
            explicitPressure, P_i, access_optional(referencePressures, j, explicitPressure, scalar_t(0.0)),
            u_ij,
            domainState,
            kernelProperties.kernelFunction,
            cs_i, access_optional(referenceCs, j, individual_cs, viscosityParams.c_s),
            alpha_i, access_optional(referenceAlphas, j, viscositySwitch, scalar_t(1.0)),
            viscosityParams, 
            False, False, rhoRec_i, rhoRec_j, PRec_i, PRec_j)
        
        gradw_ij = computeKernelGradientCRK(
            xi, xj, 
            hi, hj,
            kernelProperties, domainState,
            useCRK, Ai, Bi, gradAi, gradBi
        )
        if useGradientRenormalization:
            gradw_ij = matmul(Li, gradw_ij)
        # Balsara (1995) as a pair limiter (Garcia-Senz & Cabezon 2026 Eq. 7; Sphenix's alpha_ij = alpha_bar Bbar)
        if viscosityParams.balsaraPairLimiter:
            pi = pi * scalar_t(0.5) * (B_i + B_j)

        
        ux_ij = wp.dot(u_ij, x_ij)
        mu_ij = ux_ij /(r_ij + scalar_t(1.0e-14) * hi)

        out += apparentVolume * pi * gradw_ij * mu_ij
        
    return out



@wp.func
def computeViscosity_Func_Adjacency(
    i : wp.int32, dim: wp.int32, 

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
    individual_cs: wp.bool, queryCs: wp.array(dtype = scalar_t), referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, queryAlphas: wp.array(dtype = scalar_t), referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,
    queryVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), referenceVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), # type: ignore
    queryBalsara: wp.array(dtype = scalar_t), referenceBalsara: wp.array(dtype = scalar_t), # type: ignore
    queryStateGradients: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), referenceStateGradients: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), # type: ignore
    outputValue : Any, # type: ignore
):
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
        if not checkDirectionality_i(ki, kernelProperties.operationMode):
            return zero_like_warp(outputValue)
        
    useGradientRenormalization, Li = getL_i(correctionData, i)
    useGradHTerms, omega_i = getGradH_i(correctionData, i)
    useVolume, Vi = getVolume_i(correctionData, i)
    useCRK, Ai, Bi, gradA_i, gradB_i = getCRK_i(correctionData, i)
    vel_i = queryVelocities[i]

    cs_i = access_optional(queryCs, i, individual_cs, viscosityParams.c_s)
    alpha_i = access_optional(queryAlphas, i, viscositySwitch, scalar_t(1.0))
    P_i = access_optional(queryPressures, i, explicitPressure, scalar_t(0.0))
    J_i = queryVelocityTensor[0]
    if viscosityParams.velocityPairPolicy != wp.static(VelocityPairPolicy.Raw.value):
        J_i = queryVelocityTensor[i]
    B_i = queryBalsara[0]
    if viscosityParams.velocityPairPolicy == wp.static(VelocityPairPolicy.BalsaraLimited.value) or viscosityParams.balsaraPairLimiter:
        B_i = queryBalsara[i]
    G_i = queryStateGradients[0]
    if viscosityParams.riemannReconstruction and viscosityParams.viscosityTerm == wp.static(ViscosityTerms.RiemannDissipation.value):
        G_i = queryStateGradients[i]

    out = zero_like_warp(outputValue)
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
        
        out += computeViscosity_Func_i(
            i, dim, 
            xi, hi, mi, rhoi,
            referenceState, domainState,
            kernelProperties,

            beginIndex, numIndices, adjacencyState.neighborList if useAdjacency else gridState.sortIndex,
            ki, referenceState.kinds,

            useGradientRenormalization, Li,
            useGradHTerms, omega_i, correctionData.referenceOmegas,
            useVolume, Vi , correctionData.referenceVolumes,
            useCRK, Ai, Bi, gradA_i, gradB_i,
            vel_i, referenceVelocities,
            individual_cs, cs_i, referenceCs,
            viscositySwitch, alpha_i, referenceAlphas,
            explicitPressure, P_i, referencePressures,
            viscosityParams,
            J_i, referenceVelocityTensor,
            B_i, referenceBalsara,
            G_i, referenceStateGradients,

            outputValue,

            # Viscosity function parameters
        )
    return out



@wp.kernel
def computeViscosity_Kernel(
    queryState: Any,
    referenceState: Any,
    domainState: domainData,

    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    individual_cs: wp.bool, queryCs: wp.array(dtype = scalar_t), referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, queryAlphas: wp.array(dtype = scalar_t), referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,
    queryVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), referenceVelocityTensor: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), # type: ignore
    queryBalsara: wp.array(dtype = scalar_t), referenceBalsara: wp.array(dtype = scalar_t), # type: ignore
    queryStateGradients: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), referenceStateGradients: wp.array(dtype = matrix(shape=(Any, Any), dtype=scalar_t)), # type: ignore
    # The last parameter is always the output array and should not be changed
    outputValues : wp.array(dtype = vector(length=Any, dtype=scalar_t)) # type: ignore
):                                                                                    
    i = wp.tid()
    numParticles = queryState.positions.shape[0]
    if i >= numParticles:
        return

    outputValues[i] = computeViscosity_Func_Adjacency(
        i, domainState.dim, 
        queryState, referenceState, correctionData, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,  #queryKinds, referenceKinds,
        # The parameters above are default parameters and shold not be changed
        queryVelocities, referenceVelocities,
        individual_cs, queryCs, referenceCs,
        viscositySwitch, queryAlphas, referenceAlphas,
        explicitPressure, queryPressures, referencePressures,
        viscosityParams,
        queryVelocityTensor, referenceVelocityTensor,
        queryBalsara, referenceBalsara,
        queryStateGradients, referenceStateGradients,


        zero_like_warp(outputValues)
    )

def _viscosityDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.positions).dtype


_VISCOSITY = OperatorSpec(
    rowChunked=True,
    kernel=computeViscosity_Kernel,
    outputs=(OutputSpec(dtype=_viscosityDtype, shape=ShapeOf.QUERY),),
    extras=(
        ExtraSpec("queryVelocities", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("individualCs", ExtraKind.SCALAR),
        ExtraSpec("queryCs", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if e['individualCs'] else RowRole.REPLICATED),
        ExtraSpec("referenceCs", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if e['individualCs'] else RowRole.REPLICATED),
        ExtraSpec("viscositySwitch", ExtraKind.SCALAR),
        ExtraSpec("queryAlphas", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if e['viscositySwitch'] else RowRole.REPLICATED),
        ExtraSpec("referenceAlphas", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if e['viscositySwitch'] else RowRole.REPLICATED),
        ExtraSpec("explicitPressure", ExtraKind.SCALAR),
        ExtraSpec("queryPressures", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if e['explicitPressure'] else RowRole.REPLICATED),
        ExtraSpec("referencePressures", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if e['explicitPressure'] else RowRole.REPLICATED),
        ExtraSpec("viscosityParams", ExtraKind.SCALAR),
        ExtraSpec("queryVelocityTensor", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if needsJacobian(e['viscosityParams']) else RowRole.REPLICATED),
        ExtraSpec("referenceVelocityTensor", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if needsJacobian(e['viscosityParams']) else RowRole.REPLICATED),
        ExtraSpec("queryBalsara", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if needsBalsara(e['viscosityParams']) else RowRole.REPLICATED),
        ExtraSpec("referenceBalsara", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if needsBalsara(e['viscosityParams']) else RowRole.REPLICATED),
        ExtraSpec("queryStateGradients", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if needsStateGradients(e['viscosityParams']) else RowRole.REPLICATED),
        ExtraSpec("referenceStateGradients", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if needsStateGradients(e['viscosityParams']) else RowRole.REPLICATED),
    ),
)


