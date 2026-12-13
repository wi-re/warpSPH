"""Per-particle velocity-dissipation kernel for delta-SPH, plus
`alphaToNu`/`nuToAlpha` conversions between its two dissipation
parameterizations.

The named DualSPHysics branch uses the stock mass-weighted artificial or
laminar law documented in docs/CONFIGURATION.md. The following options
describe the other delta-SPH viscosity branches.

`inviscid=True` (the default) gives a Monaghan-style artificial-viscosity
term with coefficient `alpha * c_s * length`, where length is half the support
for Sun 2017, or the support divided by kernelXi otherwise; `inviscid=False` gives
a physical-viscosity Laplacian term with coefficient `2*(dim+2) * nu`. Both
share the switch `mu_ij = dot(vel_ij, x_ij) / (|x_ij|^2 + eps*h_i^2)`, and the
contribution is `apparentVolume * mu_ij * factor * gradW_ij /
mean(rho_i, rho_j)`. A `1e-14 * h_i^2` epsilon guards the `mu_ij` denominator
at zero separation. Contains a commented-out alternative symmetrization factor
for the physical-viscosity branch, left disabled.

`approachOnly` (default True, the historical behaviour) clamps `mu_ij <= 0` so
the term acts only on *approaching* neighbours. That clamp is an
artificial-viscosity device -- it is what makes the `inviscid=True` branch
stable -- and applying it to `inviscid=False` too is what stops that branch
from being a real physical viscosity: it halves the term and makes it
one-sided. Pass `approachOnly=False` to lift it, which turns the
`inviscid=False` branch into the Monaghan & Gingold (1983) velocity Laplacian
proper, `nu K sum_j (v_ij . x_ij)/|x_ij|^2 gradW_ij V_j` with
`K = 2(dim+2) = 8` in 2D and `10` in 3D -- De Courcy et al. 2024 Eq. (25)
verbatim, which is why ACSPH passes it (ACSPH_PLAN.md Sec. 4.1). Note this is
still the *normal-projected* form both papers use, not a shear-carrying
term; and note the `/ mean(rho_i, rho_j)`, which Eq. (25) does not have --
the shared entry point converts its configured kinematic viscosity to
`rho0 * nu`, the reference dynamic viscosity. Direct low-level callers use
that dynamic coefficient on the projected branch.
`morris=True` (with `inviscid=False`) replaces that branch with the Morris,
Fox & Zhu (1997) Eq. (8) viscous Laplacian, `sum_j m_j (mu_i + mu_j)/(rho_i
rho_j) (x_ij . gradW_ij)/(|x_ij|^2 + eta^2) v_ij`, mu = rho nu: the full
relative velocity, so it carries shear -- what a no-slip wall needs
(OPEN_PROBLEMS.md §7). `approachOnly` does not apply to it; its density
weighting is Morris' own, not the `/ mean(rho)` of the other branches.
Selected by `diffusionParams.viscousTerm = ViscosityTerm.morris1997`.
`alphaToNu`/`nuToAlpha` convert between the two coefficients (`alpha` given
`c_s`, `h`, `n=dim`, and vice versa) so a case can be configured in either
unit system.
"""

from warpSPHCore.type_config import index_t, offset_t

import warp as wp
from warp.types import vector, matrix
from dataclasses import replace
from typing import Any
import torch
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from typing import Optional, Union, Tuple
from warpSPHCore import *
from warpSPHCore.autograd.operator_spec import RowRole

__all__ = ['computeVelocityDiffusionDeltaSPH', 'nuToAlpha', 'alphaToNu']


from ...enumTypes import *

@wp.func
def computeVelocityDiffusionDeltaSPH_Func_i(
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
    
    vel_i: vector(length=Any, dtype=scalar_t), # type: ignore
    referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore

    inviscid: wp.bool, alpha: scalar_t, c_s: scalar_t, nu: scalar_t, n: wp.int32,
    approachOnly: wp.bool, morris: wp.bool, referenceDensity: scalar_t, sun2017: wp.bool, halfSupport: wp.bool, dualsphysics: wp.bool, wallFactor: scalar_t, viscousRate: wp.bool,

    # Dummy value to allow allocation
    outputValue: Any, # type: ignore
):
    # Initialize the output value
    out     = (zero_like_warp(outputValue))
    
    maxRate = scalar_t(0)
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

        apparentVolume = mj / rhoj if not useVolume else referenceVolumes[j]

        gradw_ij = computeKernelGradientCRK(
            xi, xj, 
            hi, hj,
            kernelProperties, domainState,
            useCRK, Ai, Bi, gradAi, gradBi
        )
        if useGradientRenormalization:
            gradw_ij = matmul(Li, gradw_ij)

        
        x_ij = computeDistanceVec(xi, xj, domainState)
        rr2 = wp.dot(x_ij, x_ij)
        vel_ij = vel_i - referenceVelocities[j]
        if dualsphysics:
            # DualSPHysics 5.4 JSphCpu::Interaction_ForcesFluid, h = H/2.
            # ALMOSTZERO is a squared distance in square metres.
            contrib = zero_like_warp(gradw_ij)
            if rr2 >= scalar_t(1.0e-18) and rr2 <= hi * hi:
                h = hi / scalar_t(2.0)
                denominator = rr2 + scalar_t(0.01) * h * h
                dot = wp.dot(vel_ij, x_ij)
                if viscousRate:
                    maxRate = wp.max(maxRate, dot / denominator)
                densitySum = rhoi + rhoj
                if inviscid:
                    meanDensity = densitySum / scalar_t(2.0)
                    approach = wp.min(dot, scalar_t(0.0))
                    contrib = (mj * alpha * c_s * h * approach / (meanDensity * denominator)) * gradw_ij
                else:
                    coeff = scalar_t(4.0) * mj * nu * wp.dot(x_ij, gradw_ij) / (densitySum * denominator)
                    contrib = coeff * vel_ij
                if kj == wp.int32(1):
                    contrib = wallFactor * contrib
        else:
            factor = scalar_t(0.0)
            if inviscid:
                divisor = scalar_t(2.0) if halfSupport else sphKernel_xi(kernelProperties.kernelFunction, n)
                factor = referenceDensity * alpha * c_s * hi / divisor
            else:
                factor = scalar_t(2 * (n + 2)) * referenceDensity * nu
                # factor = factor * scalar_t(2.0) # account for rhoi + rhoj in the denominator of the symmetrization term
                # factor = scalar_t(2 * (n + 2)) * factor
                # factor = factor * scalar_t(2.0) * rhoi  * rhoj / (rhoi + rhoj) # This is the standard SPH symmetrization for viscosity to ensure momentum conservation and stability.

            mu_ij = wp.dot(vel_ij, x_ij) / ((wp.dot(x_ij, x_ij)) + scalar_t(1.0e-14) * hi*hi)
            if approachOnly and mu_ij > 0:
                mu_ij = scalar_t(0.0)

            # One contribution, chosen by an if/else rather than a `continue`:
            # a `continue` in this loop broke the position adjoint (gradcheck).
            densityWeight = rhoi if sun2017 else (rhoj + rhoi) / scalar_t(2.0)
            contrib = apparentVolume * mu_ij * factor * gradw_ij / densityWeight
            if morris and not inviscid:
                # Morris et al. 1997 Eq. (8) with mu = rho nu:
                # m_j (mu_i + mu_j)/(rho_i rho_j) = V_j nu (rho_i + rho_j)/rho_i.
                # x_ij . gradW_ij < 0, so the term pulls v_i towards v_j along the
                # full relative velocity -- shear included. eta^2 = 0.0025 H^2 ~
                # Morris' (0.1 h)^2 with the support H ~ 2h; no approach clamp.
                morrisFactor = apparentVolume * nu * (rhoi + rhoj) / rhoi
                contrib = morrisFactor * wp.dot(x_ij, gradw_ij) / (wp.dot(x_ij, x_ij) + scalar_t(0.0025) * hi * hi) * vel_ij
        out += (contrib)
        
    return out, maxRate

def alphaToNu(
    alpha: float, c_s: float, h: float, n: int
):
    return alpha * c_s * h / (2 * (n + 2))
def nuToAlpha(
    nu: float, c_s: float, h: float, n: int
):
    return nu * (2 * (n + 2)) / (c_s * h)



@wp.func
def computeVelocityDiffusionDeltaSPH_Func_Adjacency(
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
    inviscid: wp.bool, alpha: scalar_t, c_s: scalar_t, nu: scalar_t, n: wp.int32,
    approachOnly: wp.bool, morris: wp.bool, referenceDensity: scalar_t, sun2017: wp.bool, halfSupport: wp.bool, dualsphysics: wp.bool, wallFactor: scalar_t, viscousRate: wp.bool,
    
    outputValue : Any, # type: ignore
):
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    if kernelProperties.operationMode != wp.static(OperationDirection.TrueAllToToAll.value):
        if not checkDirectionality_i(ki, kernelProperties.operationMode):
            return zero_like_warp(outputValue), scalar_t(0)
        
    useGradientRenormalization, Li = getL_i(correctionData, i)
    useGradHTerms, omega_i = getGradH_i(correctionData, i)
    useVolume, Vi = getVolume_i(correctionData, i)
    useCRK, Ai, Bi, gradA_i, gradB_i = getCRK_i(correctionData, i)
    
    v_i = queryVelocities[i]

    out = (zero_like_warp(outputValue))
    maxRate = scalar_t(0)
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
        contribution, cellMax = computeVelocityDiffusionDeltaSPH_Func_i(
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
            
            v_i, referenceVelocities,
            inviscid, alpha, c_s, nu, n,
            approachOnly, morris, referenceDensity, sun2017, halfSupport, dualsphysics, wallFactor, viscousRate,


            outputValue,

        )
        out += contribution
        maxRate = wp.max(maxRate, cellMax)
    return out, maxRate



@wp.kernel
def computeVelocityDiffusionDeltaSPH_Kernel(
    queryState: Any,
    referenceState: Any,
    domainState: domainData,

    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    inviscid: wp.bool, alpha: scalar_t, c_s: scalar_t, nu: scalar_t, dim: wp.int32,
    approachOnly: wp.bool, morris: wp.bool, referenceDensity: scalar_t, sun2017: wp.bool, halfSupport: wp.bool, dualsphysics: wp.bool, wallFactor: scalar_t, viscousRate: wp.bool,

    # The last parameter is always the output array and should not be changed
    outputValues : wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    maxRates: wp.array(dtype=scalar_t),
):                                                                                    
    i = wp.tid()
    numParticles = queryState.positions.shape[0]
    if i >= numParticles:
        return

    value, maxRate = computeVelocityDiffusionDeltaSPH_Func_Adjacency(
        i, domainState.dim, 0, 1, 
        queryState, referenceState, correctionData, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,  #queryKinds, referenceKinds,
        # The parameters above are default parameters and shold not be changed
        queryVelocities, referenceVelocities,
        inviscid, alpha, c_s, nu, dim,
        approachOnly, morris, referenceDensity, sun2017, halfSupport, dualsphysics, wallFactor, viscousRate,


        zero_like_warp(outputValues)
    )
    outputValues[i] = value
    if viscousRate:
        maxRates[i] = maxRate


@wp.kernel
def computeVelocityDiffusionDeltaSPH_KernelTiled(
    queryState: Any,
    referenceState: Any,
    domainState: domainData,

    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any,
    
    kernelProperties: kernelState,
    # Do not change the parameters above
    queryVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), referenceVelocities: wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    inviscid: wp.bool, alpha: scalar_t, c_s: scalar_t, nu: scalar_t, dim: wp.int32,
    approachOnly: wp.bool, morris: wp.bool, referenceDensity: scalar_t, sun2017: wp.bool, halfSupport: wp.bool, dualsphysics: wp.bool, wallFactor: scalar_t, viscousRate: wp.bool,

    # The last parameter is always the output array and should not be changed
    outputValues : wp.array(dtype = vector(length=Any, dtype=scalar_t)), # type: ignore
    maxRates: wp.array(dtype=scalar_t),
):
    # Multi-lane variant of computeVelocityDiffusionDeltaSPH_Kernel (warpSPHCore autograd/lanes.py):
    # launched dim=[N, lanes]; each lane walks a slice of i's neighbours.

    i, lane = wp.tid()
    partial, maxRate = computeVelocityDiffusionDeltaSPH_Func_Adjacency(
        i, domainState.dim, lane, wp.block_dim(),
        queryState, referenceState, correctionData, domainState,
        useAdjacency, adjacencyState, gridState, gridState.numOffsets if not useAdjacency else 1,
        kernelProperties,
        queryVelocities, referenceVelocities,
        inviscid, alpha, c_s, nu, dim,
        approachOnly, morris, referenceDensity, sun2017, halfSupport, dualsphysics, wallFactor, viscousRate,
        zero_like_warp(outputValues)
    )
    total = laneSum(partial)
    if viscousRate:
        maxRate = wp.tile_max(wp.tile(maxRate, preserve_type=True))[0]
    if lane == 0:
        outputValues[i] = total
        if viscousRate:
            maxRates[i] = maxRate


def _velocityDiffusionDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(extras["queryVelocities"]).dtype


_VELOCITY_DIFFUSION_DELTA_SPH = OperatorSpec(
    rowChunked=True,
    kernel=computeVelocityDiffusionDeltaSPH_Kernel,
    tiledKernel=computeVelocityDiffusionDeltaSPH_KernelTiled,
    outputs=(OutputSpec(dtype=_velocityDiffusionDtype), OutputSpec(dtype=scalar_t, shape=1, chunkScratch=True)),
    extras=(
        ExtraSpec("queryVelocities", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("inviscid", ExtraKind.SCALAR),
        ExtraSpec("alpha", ExtraKind.SCALAR),
        ExtraSpec("c_s", ExtraKind.SCALAR),
        ExtraSpec("nu", ExtraKind.SCALAR),
        ExtraSpec("dim", ExtraKind.SCALAR),
        ExtraSpec("approachOnly", ExtraKind.SCALAR),
        ExtraSpec("morris", ExtraKind.SCALAR),
        ExtraSpec("referenceDensity", ExtraKind.SCALAR),
        ExtraSpec("sun2017", ExtraKind.SCALAR),
        ExtraSpec("halfSupport", ExtraKind.SCALAR),
        ExtraSpec("dualsphysics", ExtraKind.SCALAR),
        ExtraSpec("wallFactor", ExtraKind.SCALAR),
        ExtraSpec("viscousRate", ExtraKind.SCALAR),
    ),
)


_VELOCITY_DIFFUSION_WITH_RATE = replace(
    _VELOCITY_DIFFUSION_DELTA_SPH,
    outputs=(_VELOCITY_DIFFUSION_DELTA_SPH.outputs[0], OutputSpec(dtype=scalar_t)),
)
