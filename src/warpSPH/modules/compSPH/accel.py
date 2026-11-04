"""compSPH pressure and artificial-viscosity acceleration.

Computes the SPH momentum-equation acceleration `-P/rho^2 gradW` plus a
Monaghan-type artificial viscosity term, symmetrizing the two one-sided kernel
gradients into their arithmetic mean. This is the current Warp force policy;
paper Eq.E.2 and native Spheral SPH retain separate support gradients for the
two pressure coefficients. Optionally applies gradient renormalization, grad-h (omega)
corrections, apparent-volume weighting, and CRK kernel correction. Also
returns the per-pair pressure and viscosity contributions (`pressureAccel_ij`,
`viscosityAccel_ij`), which `balance.py` consumes to partition thermal energy
between interacting pairs.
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
from warpSPHCore.radiusSearch import ChunkedAdjacency
from dataclasses import replace

from ..dissipation import DiffusionParameters, computePi_actual

__all__ = ['computeCompSPHAccelWarp']


@wp.func
def computeCompSPHPair(
    i:wp.int32,j:wp.int32,dim:wp.int32,
    xi:vector(length=Any,dtype=scalar_t),hi:scalar_t,mi:scalar_t,rhoi:scalar_t,
    referenceState:Any,domainState:domainData,kernelProperties:kernelState,
    useGradientRenormalization:wp.bool,Li:matrix(shape=(Any,Any),dtype=scalar_t),
    useGradHTerms:wp.bool,omega_i:scalar_t,referenceOmegas:wp.array(dtype=scalar_t),
    useVolume:wp.bool,Vi:scalar_t,referenceVolumes:wp.array(dtype=scalar_t),
    useCRK:wp.bool,Ai:scalar_t,Bi:vector(length=Any,dtype=scalar_t),gradAi:vector(length=Any,dtype=scalar_t),gradBi:matrix(shape=(Any,Any),dtype=scalar_t),
    vel_i:vector(length=Any,dtype=scalar_t),referenceVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    u_i:scalar_t,referenceEnergies:wp.array(dtype=scalar_t),
    individual_cs:wp.bool,cs_i:scalar_t,referenceCs:wp.array(dtype=scalar_t),
    viscositySwitch:wp.bool,alpha_i:scalar_t,referenceAlphas:wp.array(dtype=scalar_t),
    explicitPressure:wp.bool,P_i:scalar_t,referencePressures:wp.array(dtype=scalar_t),
    viscosityParams:DiffusionParameters,calculateDudt:wp.bool,
):
    pressureTerm_i = P_i / (rhoi*rhoi )/ (omega_i if useGradHTerms else scalar_t(1.0))
    heating = scalar_t(0.0)
    xj, hj, mj, rhoj, kj = getParticle(referenceState, j)
    vel_j = referenceVelocities[j]
    u_j = referenceEnergies[j]

    apparentVolume = access_optional(referenceVolumes, j, useVolume, mj / rhoj)


    rho_bar = scalar_t(0.5) * (rhoi + rhoj)
    rho_corr_i = rho_bar / rhoi
    rho_corr_j = rho_bar / rhoj

    pi_i = computePi_actual(
        xi, xj,
        hi, hj,
        mi, mj,
        rhoi, rhoj,
        explicitPressure, P_i, access_optional(referencePressures, j, explicitPressure, scalar_t(0.0)),
        vel_i, vel_j,
        domainState,
        kernelProperties.kernelFunction,
        cs_i, access_optional(referenceCs, j, individual_cs, viscosityParams.c_s),
        alpha_i, access_optional(referenceAlphas, j, viscositySwitch, scalar_t(1.0)),
        viscosityParams,
        False, False) * rho_corr_i
    pi_j = computePi_actual(
        xi, xj,
        hi, hj,
        mi, mj,
        rhoi, rhoj,
        explicitPressure, P_i, access_optional(referencePressures, j, explicitPressure, scalar_t(0.0)),
        vel_i, vel_j,
        domainState,
        kernelProperties.kernelFunction,
        cs_i, access_optional(referenceCs, j, individual_cs, viscosityParams.c_s),
        alpha_i, access_optional(referenceAlphas, j, viscositySwitch, scalar_t(1.0)),
        viscosityParams,
        True, False) * rho_corr_j

    gradw_i = computeKernelGradientCRK(
        xi, xj,
        hi, hi, # forces gather
        kernelProperties, domainState,
        useCRK, Ai, Bi, gradAi, gradBi
    )
    if useGradientRenormalization:
        gradw_i = matmul(Li, gradw_i)
    gradw_j = computeKernelGradientCRK(
        xi, xj,
        hj, hj, # forces scatter
        kernelProperties, domainState,
        useCRK, Ai, Bi, gradAi, gradBi
    )
    if useGradientRenormalization:
        gradw_j = matmul(Li, gradw_j)

    gatherGradient = gradw_i
    gradw_i = scalar_t(0.5) * (gradw_i + gradw_j)
    gradw_j = gradw_i # Current mean-gradient force policy; Eq.E.2 keeps the two gradients separate.


    Pj = access_optional(referencePressures, j, explicitPressure, scalar_t(0.0))
    omegaj = access_optional(referenceOmegas, j, useGradHTerms, scalar_t(1.0))
    pressureTerm_j = Pj / (rhoj*rhoj) / omegaj

    x_ij = computeDistanceVec(xi, xj, domainState)
    r_ij = safe_sqrt(wp.dot(x_ij, x_ij))
    u_ij = vel_j - vel_i
    mu_ij = wp.dot(u_ij, x_ij) / (r_ij + scalar_t(1.0e-14) * hi)
    # mu_ij = ux_ij #/ (r_ij + scalar_t(1.0e-14) * hi)

    # note that the term here should be multiplied with rho_i if it was a gradient operation
    # however, because we are computing the pressure force this cancel out with the division by rho_i in the pressure term, so we do not include it here
    # we do need to include the minus sign because the pressure force is -P gradW
    pressureTerm_ij = -(pressureTerm_i * gradw_i + pressureTerm_j * gradw_j) * mj

    viscosityTerm_ij = -scalar_t(0.5) * (pi_i * gradw_i + pi_j * gradw_j) * apparentVolume * mu_ij

    if calculateDudt:
        # Preserve the gather predictor (not the mean force gradient).
        dot = wp.dot(u_ij, gatherGradient)
        pTerm = -apparentVolume * pressureTerm_i * rhoj * dot
        vTerm = -scalar_t(0.5) * apparentVolume * pi_i * mu_ij * dot
        heating += pTerm + vTerm
    return pressureTerm_ij,viscosityTerm_ij,heating


@wp.func
def computeCompSPHAccel_Func_i(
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
    useGradHTerms: wp.bool, omega_i: scalar_t, referenceOmegas: wp.array(dtype = scalar_t),  # type: ignore
    # Whether to use actual volume (mass/density) or apparent volume for the gradient computation, and the corresponding volumes if needed.
    useVolume: bool, Vi: scalar_t, referenceVolumes: wp.array(dtype = scalar_t), # type: ignore
    # Whether to use CRK kernel correction for the computation, and the corresponding correction terms if needed.
    useCRK: bool, Ai: scalar_t, Bi: vector(length=Any, dtype=scalar_t), gradAi: vector(length=Any, dtype=scalar_t), gradBi: matrix(shape=(Any, Any), dtype=scalar_t), # type: ignore

    vel_i: vector(length=Any, dtype=scalar_t), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    u_i: scalar_t, referenceEnergies: wp.array(dtype = scalar_t), # type: ignore

    individual_cs: wp.bool, cs_i: scalar_t, referenceCs: wp.array(dtype = scalar_t), # type: ignore
    viscositySwitch: wp.bool, alpha_i: scalar_t, referenceAlphas: wp.array(dtype = scalar_t), # type: ignore
    explicitPressure: wp.bool, P_i: scalar_t, referencePressures: wp.array(dtype = scalar_t), # type: ignore
    viscosityParams: DiffusionParameters,

    calculateDudt: wp.bool, retainPairs: wp.bool,
    # Dummy value to allow allocation
    pressureAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    viscosityAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
):
    out = zero_like_warp(xi)
    heating = scalar_t(0.0)
    for neighborIndex in range(numIndices):
        jj = beginIndex + offset_t(neighborIndex)
        j = wp.int32(offsetArray[jj])
        if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
            if not checkDirectionality_j(referenceKinds[j],kernelProperties.operationMode):
                continue
        ap,av,thermal = computeCompSPHPair(
            i,j,dim,xi,hi,mi,rhoi,referenceState,domainState,kernelProperties,
            useGradientRenormalization,Li,useGradHTerms,omega_i,referenceOmegas,
            useVolume,Vi,referenceVolumes,useCRK,Ai,Bi,gradAi,gradBi,
            vel_i,referenceVelocities,u_i,referenceEnergies,
            individual_cs,cs_i,referenceCs,viscositySwitch,alpha_i,referenceAlphas,
            explicitPressure,P_i,referencePressures,viscosityParams,calculateDudt)
        if retainPairs:
            pressureAccel_ij[jj] = ap
            viscosityAccel_ij[jj] = av
        out += ap + av
        heating += thermal
    return out,heating


@wp.func
def computeCompSPHAccel_Func_Adjacency(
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
    calculateDudt: wp.bool, retainPairs: wp.bool,
    accel: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    pressureAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    viscosityAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)) # type: ignore
):
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
        if not checkDirectionality_i(ki, kernelProperties.operationMode):
            return zero_like_warp(accel[i]), scalar_t(0.0)

    useGradientRenormalization, Li = getL_i(correctionData, i)
    useGradHTerms, omega_i = getGradH_i(correctionData, i)
    useVolume, Vi = getVolume_i(correctionData, i)
    useCRK, Ai, Bi, gradA_i, gradB_i = getCRK_i(correctionData, i)
    vel_i = queryVelocities[i]

    cs_i = access_optional(queryCs, i, individual_cs, viscosityParams.c_s)
    alpha_i = access_optional(queryAlphas, i, viscositySwitch, scalar_t(1.0))
    u_i = queryEnergies[i]
    P_i = access_optional(queryPressures, i, explicitPressure, scalar_t(0.0))

    out = zero_like_warp(accel[i])
    heating = scalar_t(0.0)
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
        partial, thermal = computeCompSPHAccel_Func_i(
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
            u_i, referenceEnergies,
            individual_cs, cs_i, referenceCs,
            viscositySwitch, alpha_i, referenceAlphas,
            explicitPressure, P_i, referencePressures,
            viscosityParams,

            calculateDudt, retainPairs, pressureAccel_ij, viscosityAccel_ij
        )
        out += partial
        heating += thermal
    return out, heating



@wp.kernel
def computeCompSPHAccel_Kernel(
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
    calculateDudt: wp.bool, retainPairs: wp.bool,
    # Outputs
    accel : wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    pressureAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    viscosityAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    dudt: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    numParticles = queryState.positions.shape[0]
    if i >= numParticles:
        return

    acceleration, heating = computeCompSPHAccel_Func_Adjacency(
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
        calculateDudt, retainPairs, accel, pressureAccel_ij, viscosityAccel_ij
    )

    accel[i] = acceleration
    dudt[i] = heating

@wp.kernel
def computeCompSPHAccel_KernelTiled(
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
    calculateDudt: wp.bool, retainPairs: wp.bool,
    # Outputs
    accel : wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    pressureAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    viscosityAccel_ij: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    dudt: wp.array(dtype=scalar_t),
):
    # Multi-lane variant of computeCompSPHAccel_Kernel (warpSPHCore autograd/lanes.py):
    # launched dim=[N, lanes]; each lane walks a slice of i's neighbours.
    i, lane = wp.tid()
    partial, thermal = computeCompSPHAccel_Func_Adjacency(
        i, domainState.dim, lane, wp.block_dim(),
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
        calculateDudt, retainPairs, accel, pressureAccel_ij, viscosityAccel_ij
    )
    total = laneSum(partial)
    thermalTotal = laneSum(thermal)
    if lane == 0:
        accel[i] = total
        dudt[i] = thermalTotal

def _compSPHAccelPairShape(ctx, extras):
    return ctx.adjacency.paddedJ.shape[0] if extras.get('retainPairs',True) else 1   # per-edge outputs have the PADDED capacity (a fixed shape for a graph); the kernels fill the first numEdges


def _compSPHAccelDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.positions).dtype


_COMPSPH_ACCEL = OperatorSpec(
    kernel=computeCompSPHAccel_Kernel,
    tiledKernel=computeCompSPHAccel_KernelTiled,
    outputs=(
        OutputSpec(dtype=_compSPHAccelDtype, shape=ShapeOf.QUERY),
        OutputSpec(dtype=_compSPHAccelDtype, shape=_compSPHAccelPairShape),
        OutputSpec(dtype=_compSPHAccelDtype, shape=_compSPHAccelPairShape),
        OutputSpec(dtype=scalar_t, shape=ShapeOf.QUERY),
    ),
    extras=(
        ExtraSpec("queryVelocities", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("queryEnergies", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceEnergies", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("individualCs", ExtraKind.SCALAR),
        ExtraSpec("queryCs", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if e['individualCs'] else RowRole.REPLICATED),
        ExtraSpec("referenceCs", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if e['individualCs'] else RowRole.REPLICATED),
        ExtraSpec("viscositySwitch", ExtraKind.SCALAR),
        ExtraSpec("queryAlphas", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if e['viscositySwitch'] else RowRole.REPLICATED),
        ExtraSpec("referenceAlphas", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if e['viscositySwitch'] else RowRole.REPLICATED),
        ExtraSpec("explicitPressure", ExtraKind.SCALAR),
        ExtraSpec("queryPressures", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if e['explicitPressure'] else RowRole.REPLICATED),
        ExtraSpec("referencePressures", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if e['explicitPressure'] else RowRole.REPLICATED),
        ExtraSpec("conductivityParams", ExtraKind.SCALAR),
        ExtraSpec("calculateDudt", ExtraKind.SCALAR),
        ExtraSpec("retainPairs", ExtraKind.SCALAR),
    ),
)


# Same floating kernel/pair function; unread ABI pair outputs stay one element.
_CHUNK_FORCE = replace(_COMPSPH_ACCEL, rowChunked=True, outputs=(
    _COMPSPH_ACCEL.outputs[0], OutputSpec(dtype=_compSPHAccelDtype, shape=1, chunkScratch=True),
    OutputSpec(dtype=_compSPHAccelDtype, shape=1, chunkScratch=True), _COMPSPH_ACCEL.outputs[3]))


def computeCompSPHAccelWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    conductivityParams: DiffusionParameters,
    queryEnergies: Optional[torch.Tensor] = None, referenceEnergies: Optional[torch.Tensor] = None,
    queryVelocities : Optional[torch.Tensor] = None, referenceVelocities: Optional[torch.Tensor] = None,
    queryCs: Optional[torch.Tensor] = None, referenceCs: Optional[torch.Tensor] = None,
    queryAlphas: Optional[torch.Tensor] = None, referenceAlphas: Optional[torch.Tensor] = None,
    queryPressures: Optional[torch.Tensor] = None, referencePressures: Optional[torch.Tensor] = None,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    *, returnDudt: bool = False, retainPairs: bool = True,
):
    if isinstance(adjacency, ChunkedAdjacency) and retainPairs:
        raise NotImplementedError('Chunked force dispatch requires retainPairs=False; expanded pair arrays are not supported.')

    if adjacency is None or isinstance(adjacency, CompactHashMap):
        raise ValueError("This module requires an adjacency structure.")
    if referenceVelocities is None:
        referenceVelocities = queryVelocities
    if referenceCs is None:
        referenceCs = queryCs
    if referenceAlphas is None:
        referenceAlphas = queryAlphas
    if referencePressures is None:
        referencePressures = queryPressures
    with record_function("warpSPH[computeCompSPHAccel]"):
        with record_function("warpSPH[computeCompSPHAccel] - Preprocessing"):
            # Preprocessing and input validation
            device = queryParticles.positions.device
            # args, device, dim = parseArguments(
            #     queryParticles, operationProperties, domain,
            #     queryVolumes, referenceVolumes,
            #     adjacency,
            #     referenceParticles,
            #     crkState,
            #     gradHState,
            #     renormalizationState,
            # )

            referenceParticles = referenceParticles if referenceParticles is not None else queryParticles

            queryEnergies_ = queryEnergies if queryEnergies is not None else (queryParticles.internalEnergies if hasattr(queryParticles, 'internalEnergies') else None)
            queryVelocities_ = queryVelocities if queryVelocities is not None else (queryParticles.velocities if hasattr(queryParticles, 'velocities') else None)
            queryCs_ = queryCs if queryCs is not None else (queryParticles.soundspeeds if hasattr(queryParticles, 'soundspeeds') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))
            queryAlphas_ = queryAlphas if queryAlphas is not None else (queryParticles.alphas if hasattr(queryParticles, 'alphas') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))
            queryPressures_ = queryPressures if queryPressures is not None else (queryParticles.pressures if hasattr(queryParticles, 'pressures') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))

            referenceEnergies_ = referenceEnergies if referenceEnergies is not None else (referenceParticles.internalEnergies if hasattr(referenceParticles, 'internalEnergies') else None)
            referenceVelocities_ = referenceVelocities if referenceVelocities is not None else (referenceParticles.velocities if hasattr(referenceParticles, 'velocities') else None)
            referenceCs_ = referenceCs if referenceCs is not None else (referenceParticles.soundspeeds if hasattr(referenceParticles, 'soundspeeds') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))
            referenceAlphas_ = referenceAlphas if referenceAlphas is not None else (referenceParticles.alphas if hasattr(referenceParticles, 'alphas') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))
            referencePressures_ = referencePressures if referencePressures is not None else (referenceParticles.pressures if hasattr(referenceParticles, 'pressures') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))

            if queryAlphas is not None or (hasattr(queryParticles, 'alphas') and queryParticles.alphas is not None):
                viscositySwitch = True
            else:
                viscositySwitch = False
            if queryCs is not None or (hasattr(queryParticles, 'soundspeeds') and queryParticles.soundspeeds is not None):
                individual_cs = True
            else:
                individual_cs = False

            if queryPressures is not None or (hasattr(queryParticles, 'pressures') and queryParticles.pressures is not None):
                explicitPressure = True
            else:
                explicitPressure = False

            if queryVelocities_ is None:
                raise ValueError("Velocities must be provided either through queryVelocities or as a property of queryParticles.")
            if queryEnergies_ is None:
                raise ValueError("Energies must be provided either through queryEnergies or as a property of queryParticles.")

        with record_function("warpSPH[computeCompSPHAccel] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            selected=_CHUNK_FORCE if isinstance(adjacency,ChunkedAdjacency) else _COMPSPH_ACCEL
            from ...native import backend
            if backend()=='native':
                from .native.nt_comp import native_spec
                selected=native_spec(selected)
            result = launchOperator(
                selected, ctx,
                queryVelocities=queryVelocities_, referenceVelocities=referenceVelocities_,
                queryEnergies=queryEnergies_, referenceEnergies=referenceEnergies_,
                individualCs=individual_cs, queryCs=queryCs_, referenceCs=referenceCs_,
                viscositySwitch=viscositySwitch, queryAlphas=queryAlphas_, referenceAlphas=referenceAlphas_,
                explicitPressure=explicitPressure, queryPressures=queryPressures_, referencePressures=referencePressures_,
                conductivityParams=conductivityParams, calculateDudt=returnDudt, retainPairs=retainPairs,
            )
            return result if returnDudt else result[:3]


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeCompSPHAccel_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result
