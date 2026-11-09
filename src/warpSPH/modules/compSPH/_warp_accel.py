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
from ._warp_precise_pair import wide,keep_vector,keep_scalar,shadow_pair,regular_scale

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
    # Preserve every primal output. Only the smooth local differential of
    # these conditioned inverse-radius laws uses wider working precision.
    if wp.static(scalar_t==wp.float32):
        if kernelProperties.kernelFunction==0 and (viscosityParams.viscosityTerm==1 or viscosityParams.viscosityTerm==11):
            regular=regular_scale(r_ij,hi,hj,rhoi,rhoj,dim)
            regular=regular and wp.isfinite(mj) and wp.isfinite(apparentVolume) and wp.isfinite(omega_i) and wp.isfinite(omegaj) and wp.isfinite(P_i) and wp.isfinite(Pj)
            regular=regular and wp.isfinite(cs_i) and wp.isfinite(access_optional(referenceCs,j,individual_cs,viscosityParams.c_s)) and wp.isfinite(alpha_i) and wp.isfinite(access_optional(referenceAlphas,j,viscositySwitch,scalar_t(1)))
            regular=regular and wp.isfinite(viscosityParams.c_s) and wp.isfinite(viscosityParams.C_l) and wp.isfinite(viscosityParams.C_q) and wp.isfinite(heating)
            for c in range(wp.static(len(xi))):
                regular=regular and wp.isfinite(vel_i[c]) and wp.isfinite(vel_j[c]) and wp.isfinite(pressureTerm_ij[c]) and wp.isfinite(viscosityTerm_ij[c])
                if useCRK:
                    regular=regular and wp.isfinite(Ai) and wp.isfinite(Bi[c]) and wp.isfinite(gradAi[c])
                    for e in range(wp.static(len(xi))):regular=regular and wp.isfinite(gradBi[c,e])
                if useGradientRenormalization:
                    for e in range(wp.static(len(xi))):regular=regular and wp.isfinite(Li[c,e])
            if regular:
                dx=wide(xi)-wide(xj)
                for d in range(wp.static(len(xi))):
                    if domainState.periodicity[d]:
                        winding=wp.round((xi[d]-xj[d]-x_ij[d])/(domainState.domainMax[d]-domainState.domainMin[d]))
                        if wp.isfinite(winding) and wp.abs(winding)<=scalar_t(16777216):
                            dx[d]+=wp.float64(winding)*(wp.float64(domainState.domainMin[d])-wp.float64(domainState.domainMax[d]))
                        else:regular=False
                    regular=regular and wp.isfinite(dx[d]) and wp.abs(dx[d]-wp.float64(x_ij[d]))<=wp.float64(9.5367431640625e-7)*wp.float64(r_ij)
                if viscosityParams.monaghanSwitch:
                    regular=regular and ((wp.dot(wide(vel_i)-wide(vel_j),dx)>wp.float64(0))==(wp.dot(vel_i-vel_j,x_ij)>scalar_t(0)))
                if regular:
                    sap,sav,st=shadow_pair(
                        dx,hi,hj,rhoi,rhoj,mj,
                        wp.float64(apparentVolume) if useVolume else wp.float64(mj)/wp.float64(rhoj),
                        P_i,Pj,omega_i if useGradHTerms else scalar_t(1),omegaj,vel_i,vel_j,
                        cs_i,access_optional(referenceCs,j,individual_cs,viscosityParams.c_s),
                        alpha_i,access_optional(referenceAlphas,j,viscositySwitch,scalar_t(1)),
                        viscosityParams,resolveNormalization(kernelProperties),
                        sphKernel_xi(kernelProperties.kernelFunction,dim) if viscosityParams.correctXi else scalar_t(1),
                        useCRK,Ai,Bi,gradAi,gradBi,useGradientRenormalization,Li,calculateDudt,
                        viscosityParams.monaghanSwitch and wp.dot(vel_i-vel_j,x_ij)>scalar_t(0))
                    return keep_vector(pressureTerm_ij,sap),keep_vector(viscosityTerm_ij,sav),keep_scalar(heating,st)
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


