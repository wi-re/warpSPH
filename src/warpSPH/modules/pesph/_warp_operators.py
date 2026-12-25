"""Two neighbour passes for both PESPH variants, using the core operator API.

The first pass gathers n, y, their support derivatives and mass density at
h_i. The second evaluates the conservative per-side force and conjugate
thermal work. Kernel evaluation, periodicity, adjacency/grid traversal and
autograd launching use warpSPHCore. No pair arrays survive either pass.
"""

from typing import Any

import warp as wp
from warp.types import vector
from warpSPHCore import (
    Corrections, ExtraKind, ExtraSpec, OperationProperties, OperatorSpec,
    OutputSpec, RowRole, ShapeOf, SPHContext, SupportScheme, adjacencyData,
    castTorchToWarpAsBuiltins, checkOffset, domainData, getParticle, gridData,
    kernelState, launchOperator, scalar_t, sphKernel, sphKernelDkDh,
    sphKernelGradient, zero_like_warp,
)
from warpSPHCore.type_config import index_t, offset_t
from warpSPHCore.profiling import record_function

from ..density.moments import gatherDensityMoments

from .thermodynamics import PressureSums, closePressure, pressureWeights
from .chunked import pesphInputs


@wp.func
def _neighborRange(i: wp.int32, state: Any, domain: domainData,
                   useAdjacency: wp.bool, adjacency: adjacencyData,
                   grid: gridData, offset: wp.int32):
    begin = offset_t(0)
    count = wp.int32(0)
    if useAdjacency:
        begin = adjacency.neighborOffsets[i]
        count = adjacency.numNeighbors[i]
    else:
        gridBegin, count = checkOffset(
            i, state.positions, grid.numCells, grid.D, offset,
            grid.cellOffsets, grid.hashTable, grid.cellTable,
            domain.periodicity, grid.qMin, grid.qMax, grid.hCell)
        begin = offset_t(gridBegin)
        if gridBegin < 0:
            count = wp.int32(0)
    return begin, count


_PressureMoments = wp.types.vector(length=4, dtype=scalar_t)


@wp.func
def _pressurePair(
    i: int, slot: index_t, xi: Any, hi: scalar_t, positions: Any,
    masses: wp.array(dtype=scalar_t), weights: wp.array(dtype=scalar_t),
    domain: domainData, kernel: kernelState,
):
    j = int(slot)
    xj = positions[j]
    value = sphKernel(xi, xj, hi, hi, kernel, domain)
    derivative = sphKernelDkDh(xi, xj, hi, hi, kernel, domain)
    # PESPH closes on number and pressure derivatives. An unused mass
    # derivative would still enter Warp's adjoint at singular kernels.
    return masses[j], value, scalar_t(0.), _PressureMoments(
        value, weights[j] * value, derivative, weights[j] * derivative)


@wp.kernel
def _pressureSums(
    queryState: Any, referenceState: Any, domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any, kernelProperties: kernelState,
    weights: wp.array(dtype=scalar_t),
    numberDensity: wp.array(dtype=scalar_t), weightedSum: wp.array(dtype=scalar_t),
    numberDerivative: wp.array(dtype=scalar_t), weightedDerivative: wp.array(dtype=scalar_t),
    massDensity: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    if i >= queryState.positions.shape[0]:
        return
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    rho = scalar_t(0.)
    supportDerivative = scalar_t(0.)
    moments = _PressureMoments(scalar_t(0.))
    numOffsets = wp.int32(1)
    if not useAdjacency:
        numOffsets = gridState.numOffsets
    for o in range(numOffsets):
        begin, count = _neighborRange(i, queryState, domainState, useAdjacency,
                                      adjacencyState, gridState, o)
        rho, supportDerivative, moments = gatherDensityMoments(
            _pressurePair, begin, count, adjacencyState.neighborList if useAdjacency else gridState.sortIndex,
            i, xi, hi, referenceState.positions, referenceState.masses,
            weights, domainState, kernelProperties, rho, supportDerivative, moments)
    numberDensity[i] = moments[0]
    weightedSum[i] = moments[1]
    numberDerivative[i] = moments[2]
    weightedDerivative[i] = moments[3]
    massDensity[i] = rho


@wp.kernel
def _pressureForce(
    queryState: Any, referenceState: Any, domainState: domainData,
    useAdjacency: wp.bool, adjacencyState: adjacencyData, gridState: gridData,
    correctionData: Any, kernelProperties: kernelState,
    queryVelocities: wp.array(dtype=vector(length=Any, dtype=scalar_t)),
    referenceVelocities: wp.array(dtype=vector(length=Any, dtype=scalar_t)),
    queryWeights: wp.array(dtype=scalar_t), referenceWeights: wp.array(dtype=scalar_t),
    queryFactors: wp.array(dtype=scalar_t), referenceFactors: wp.array(dtype=scalar_t),
    queryGradH: wp.array(dtype=scalar_t), referenceGradH: wp.array(dtype=scalar_t),
    rowStart: wp.int32,
    acceleration: wp.array(dtype=vector(length=Any, dtype=scalar_t)),
    thermalWork: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    if i >= queryState.positions.shape[0]:
        return
    xi, hi, mi, rhoi, ki = getParticle(queryState, i)
    acc = zero_like_warp(acceleration[i])
    work = scalar_t(0.0)
    numOffsets = wp.int32(1)
    if not useAdjacency:
        numOffsets = gridState.numOffsets
    for o in range(numOffsets):
        begin, count = _neighborRange(i, queryState, domainState, useAdjacency,
                                      adjacencyState, gridState, o)
        for k in range(count):
            j = wp.int32(0)
            if useAdjacency:
                j = wp.int32(adjacencyState.neighborList[begin + offset_t(k)])
            else:
                j = wp.int32(gridState.sortIndex[begin + offset_t(k)])
            if i + rowStart == j:
                continue
            xj, hj, mj, rhoj, kj = getParticle(referenceState, j)
            gradWi = sphKernelGradient(xi, xj, hi, hi, kernelProperties, domainState)
            gradWj = sphKernelGradient(xi, xj, hj, hj, kernelProperties, domainState)
            # w_i*w_j*fH_ij = w_i*(w_j-b_i): avoid a division by w_j.
            # Scale each weight before multiplying the second weight. The
            # raw product can overflow/underflow in otherwise valid units.
            left = (queryWeights[i] * queryFactors[i] / mi) * (referenceWeights[j] - queryGradH[i])
            right = (referenceWeights[j] * referenceFactors[j] / mi) * (queryWeights[i] - referenceGradH[j])
            acc -= left * gradWi + right * gradWj
            work += left * wp.dot(queryVelocities[i] - referenceVelocities[j], gradWi)
    acceleration[i] = acc
    thermalWork[i] = work


def _scalarDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.densities).dtype


def _vectorDtype(ctx, extras):
    return castTorchToWarpAsBuiltins(ctx.query.positions).dtype


_SUMS = OperatorSpec(
    rowChunked=True,
    kernel=_pressureSums,
    outputs=tuple(OutputSpec(dtype=_scalarDtype, shape=ShapeOf.QUERY) for _ in range(5)),
    extras=(ExtraSpec('weights', ExtraKind.TENSOR, RowRole.REFERENCE),),
)
_FORCE = OperatorSpec(
    rowChunked=True,
    kernel=_pressureForce,
    outputs=(OutputSpec(dtype=_vectorDtype, shape=ShapeOf.QUERY),
             OutputSpec(dtype=_scalarDtype, shape=ShapeOf.QUERY)),
    extras=tuple(ExtraSpec(prefix + name, ExtraKind.TENSOR, role)
                 for name in ('Velocities', 'Weights', 'Factors', 'GradH')
                 for prefix, role in (('query', RowRole.QUERY), ('reference', RowRole.REFERENCE)))
           + (ExtraSpec('rowStart', ExtraKind.SCALAR, RowRole.ROW_START),),
)


