"""Pressure-force operator supporting several pressure-symmetrization
formulations selected via `enumTypes.PressureForceScheme`
(`conservative`, `nonConservative`, an Antuono-style surface-aware blend,
one-sided `i`/`j`, and `symmetric`). The Antuono formulation is the Tensile
Instability Control switch of Sun, Colagrossi, Marrone, Antuono & Zhang,
*Multi-resolution Delta-plus-SPH with tensile instability control*, Comput.
Phys. Commun. 224:63-80 (2018) (`sun2018`), Eq. (9): it switches to the
symmetric form when the *query* particle's own pressure is non-negative, or
the query particle is flagged as a free-surface particle (`querySurfaceMask`),
and falls back to the antisymmetric ("conservative") form only when the query
particle is both in tension and away from the free surface. The condition is
on the query particle alone -- the reference particle's pressure does not
participate in the switch, per the equation. Output is the negated
pressure-gradient term divided by density.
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
from warpSPHCore.autograd.operator_spec import RowRole


from warpSPHCore.kernels.kernelFunctions.cubicSpline import cubicSpline_k
from ...enumTypes import PressureForceScheme

__all__ = ['computePressureSurfaceAwareWarp']

@wp.func
def pairPressure(form: wp.int32, Pi: scalar_t, Pj: scalar_t, surface: wp.int32,
                 rhoi: scalar_t, rhoj: scalar_t) -> scalar_t:
    """Pair pressure before volume weighting and division by the query density."""
    if form == wp.static(wp.int32(PressureForceScheme.conservative.value)):
        return Pj - Pi
    if form == wp.static(wp.int32(PressureForceScheme.nonConservative.value)):
        return Pj + Pi
    if form == wp.static(wp.int32(PressureForceScheme.Antuono.value)):
        return (Pj + Pi) if Pi >= scalar_t(0) or surface == 1 else (Pj - Pi)
    if form == wp.static(wp.int32(PressureForceScheme.i.value)):
        return Pi
    if form == wp.static(wp.int32(PressureForceScheme.j.value)):
        return Pj
    if form == wp.static(wp.int32(PressureForceScheme.symmetric.value)):
        # V_j = mj / rhoj and the outer division by rhoi leave the mass weight mj.
        return (Pj / (rhoj * rhoj) + Pi / (rhoi * rhoi)) * (rhoi * rhoj)
    return scalar_t(0)


@wp.func
def _cubicTensilePressure(pi: scalar_t, pj: scalar_t, rhoi: scalar_t, rhoj: scalar_t,
                         distance2: scalar_t, support: scalar_t, dim: wp.int32):
    # FunSphKernel.h::GetKernelCubic_Tensil, multiplied by rho_i*rho_j to
    # use the same pair volume and outer density division as the pressure sum.
    q = safe_sqrt(distance2) / support
    # Stock uses W(2h/3); Core's support radius is H=2h. Normalization cancels.
    ratio = cubicSpline_k(q, dim) / cubicSpline_k(scalar_t(1) / scalar_t(3), dim)
    ratio2 = ratio * ratio
    factor_i = scalar_t(0.01) if pi > scalar_t(0) else scalar_t(-0.2)
    factor_j = scalar_t(0.01) if pj > scalar_t(0) else scalar_t(-0.2)
    return ratio2 * ratio2 * (factor_i * pi * (rhoj / rhoi) + factor_j * pj * (rhoi / rhoj))


@wp.func
def computePressureSurfaceAware_Func_i(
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
    useGradHTerms: wp.bool, PressureSurfaceAware_i: scalar_t, referencePressureSurfaceAwares: wp.array(dtype = scalar_t),  # type: ignore
    # Whether to use actual volume (mass/density) or apparent volume for the gradient computation, and the corresponding volumes if needed.
    useVolume: bool, Vi: scalar_t, referenceVolumes: wp.array(dtype = scalar_t), # type: ignore
    # Whether to use CRK kernel correction for the computation, and the corresponding correction terms if needed.
    useCRK: bool, Ai: scalar_t, Bi: vector(length=Any, dtype=scalar_t), gradAi: vector(length=Any, dtype=scalar_t), gradBi: matrix(shape=(Any, Any), dtype=scalar_t), # type: ignore
    
    P_i: scalar_t, referencePressures: wp.array(dtype = scalar_t), # type: ignore
    mask_i: wp.int32, referenceSurfaceMask: wp.array(dtype = wp.int32), # type: ignore
    pressureTerm: wp.int32, dualsphysics: wp.bool, # type: ignore

    # Dummy value to allow allocation
    outputValue: Any, # type: ignore
):
    # Initialize the output value
    out     = (zero_like_warp(outputValue))
    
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
        P_j = access_optional(referencePressures, j, referencePressures.shape[0] > 1, referencePressures[0])
        mask_j = access_optional(referenceSurfaceMask, j, referenceSurfaceMask.shape[0] > 1, 0)

        apparentVolume = mj / rhoj if not useVolume else referenceVolumes[j]
        
        gradw_ij = computeKernelGradientCRK(
            xi, xj, 
            hi, hj,
            kernelProperties, domainState,
            useCRK, Ai, Bi, gradAi, gradBi
        )
        if useGradientRenormalization:
            gradw_ij = matmul(Li, gradw_ij)

        p_ij = pairPressure(pressureTerm, P_i, P_j, mask_i, rhoi, rhoj)
        if dualsphysics:
            r = computeDistanceVec(xi, xj, domainState)
            rr2 = wp.dot(r, r)
            if rr2 < scalar_t(1e-18) or rr2 > hi * hi:
                p_ij = scalar_t(0)
            elif kernelProperties.kernelFunction == wp.static(KernelFunctions.CubicSpline.value):
                p_ij += _cubicTensilePressure(P_i, P_j, rhoi, rhoj, rr2, hi, dim)
        out += (apparentVolume * p_ij * gradw_ij)
        
    return out



@wp.func
def computePressureSurfaceAware_Func_Adjacency(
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
    
    queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    querySurfaceMask: wp.array(dtype = wp.int32), referenceSurfaceMask: wp.array(dtype = wp.int32), # type: ignore
    queryMaskIsField: wp.int32, pressureTerm: wp.int32, dualsphysics: wp.bool, # type: ignore

    outputValue : Any, # type: ignore
):
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
        if not checkDirectionality_i(ki, kernelProperties.operationMode):
            return (zero_like_warp(outputValue))
        
    useGradientRenormalization, Li = getL_i(correctionData, i)
    useGradHTerms, omega_i = getGradH_i(correctionData, i)
    useVolume, Vi = getVolume_i(correctionData, i)
    useCRK, Ai, Bi, gradA_i, gradB_i = getCRK_i(correctionData, i)
    
    P_i = access_optional(queryPressures, i, queryPressures.shape[0] > 1, queryPressures[0])
    mask_i = access_optional(querySurfaceMask, i, queryMaskIsField != 0,0)

    out = (zero_like_warp(outputValue))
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
        out += computePressureSurfaceAware_Func_i(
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
            
            P_i, referencePressures,
            mask_i, referenceSurfaceMask,
            pressureTerm, dualsphysics,


            outputValue,

            # PressureSurfaceAware function parameters
        )
    return out



@wp.kernel
def computePressureSurfaceAware_Kernel(
    queryState: Any,
    referenceState: Any,
    domainState: domainData,

    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    querySurfaceMask: wp.array(dtype = wp.int32), referenceSurfaceMask: wp.array(dtype = wp.int32), # type: ignore
    queryMaskIsField: wp.int32, pressureTerm: wp.int32, dualsphysics: wp.bool, # type: ignore
    # The last parameter is always the output array and should not be changed
    outputValues : wp.array(dtype = vector(length=Any, dtype=scalar_t)) # type: ignore
):                                                                                    
    i = wp.tid()
    numParticles = queryState.positions.shape[0]
    if i >= numParticles:
        return

    outputValues[i] = -(computePressureSurfaceAware_Func_Adjacency(
        i, domainState.dim, 0, 1, 
        queryState, referenceState, correctionData, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,  #queryKinds, referenceKinds,
        # The parameters above are default parameters and shold not be changed
        queryPressures, referencePressures,
        querySurfaceMask, referenceSurfaceMask,
        queryMaskIsField, pressureTerm, dualsphysics,

        zero_like_warp(outputValues)
    )) / queryState.densities[i]


@wp.kernel
def computePressureSurfaceAware_KernelTiled(
    queryState: Any,
    referenceState: Any,
    domainState: domainData,

    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryPressures: wp.array(dtype = scalar_t), referencePressures: wp.array(dtype = scalar_t), # type: ignore
    querySurfaceMask: wp.array(dtype = wp.int32), referenceSurfaceMask: wp.array(dtype = wp.int32), # type: ignore
    queryMaskIsField: wp.int32, pressureTerm: wp.int32, dualsphysics: wp.bool, # type: ignore
    # The last parameter is always the output array and should not be changed
    outputValues : wp.array(dtype = vector(length=Any, dtype=scalar_t)) # type: ignore
):
    # Multi-lane variant of computePressureSurfaceAware_Kernel (warpSPHCore autograd/lanes.py):
    # launched dim=[N, lanes]; each lane walks a slice of i's neighbours.

    i, lane = wp.tid()
    partial = computePressureSurfaceAware_Func_Adjacency(
        i, domainState.dim, lane, wp.block_dim(),
        queryState, referenceState, correctionData, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,
        queryPressures, referencePressures,
        querySurfaceMask, referenceSurfaceMask,
        queryMaskIsField, pressureTerm, dualsphysics,
        zero_like_warp(outputValues)
    )
    total = laneSum(partial)
    if lane == 0:
        outputValues[i] = -(total) / queryState.densities[i]


def _surfaceAwareDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.positions).dtype


_PRESSURE_SURFACE_AWARE = OperatorSpec(
    rowChunked=True,
    kernel=computePressureSurfaceAware_Kernel,
    tiledKernel=computePressureSurfaceAware_KernelTiled,
    outputs=(OutputSpec(dtype=_surfaceAwareDtype, shape=ShapeOf.QUERY),),
    extras=(
        ExtraSpec("queryPressures", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["queryPressures"].shape[0] == 1 else RowRole.QUERY),
        ExtraSpec("referencePressures", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["referencePressures"].shape[0] == 1 else RowRole.REFERENCE),
        ExtraSpec("querySurfaceMask", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["querySurfaceMask"].shape[0] == 1 else RowRole.QUERY),
        ExtraSpec("referenceSurfaceMask", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["referenceSurfaceMask"].shape[0] == 1 else RowRole.REFERENCE),
        ExtraSpec("queryMaskIsField", ExtraKind.SCALAR),
        ExtraSpec("pressureTerm", ExtraKind.SCALAR),
        ExtraSpec("dualsphysics", ExtraKind.SCALAR),
    ),
)


