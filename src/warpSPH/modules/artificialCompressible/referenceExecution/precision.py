"""Explicit arithmetic probes; physical storage and the source path stay fixed.

The pressure probe recomputes only the source pressure quadrature on the same
ordered stage pairs and native-precision gradients. It balances gravity before
casting back to field precision. It is not a replacement momentum model.
"""
from typing import Any
import numpy as np
import torch
import warp as wp
from warpSPHCore import *
from warpSPHCore.type_config import offset_t
from .. import dyngpusphOperators as ops

vec2 = ops.vec2


@wp.func
def wendland2_gradient64(r:wp.vec2d,R:wp.float64,epsilon:wp.float64):
    """Existing 2D Wendland2 gradient, with each operation evaluated in FP64.

    Keep the native normalization epsilon explicit; this changes arithmetic,
    not the near-zero regularization convention. Native pair/cutoff unchanged.
    """
    distance=wp.sqrt(wp.dot(r,r))
    q=distance/R
    if q>wp.float64(1.0):return wp.vec2d(wp.float64(0.0))
    direction=r/wp.max(distance,epsilon)
    a=wp.float64(1.0)-q
    derivative=wp.float64(-20.0)*q*(a*a*a)
    normalization=(wp.float64(7.0)/wp.float64(np.pi))/(R*R*R)
    return direction*(derivative*normalization)


@wp.kernel
def _pressure_balance(query: Any, reference: Any, domain: domainData,
        useAdjacency: wp.bool, adjacency: adjacencyData, grid: gridData,
        correction: Any, properties: kernelState,
        cellPositions: Any, cells: wp.bool, cellOrigin: vec2, nx: wp.int32, ny: wp.int32, stableDistance:wp.bool,
        pressures: Any, bodyForce: Any, doublePairs: wp.bool, doubleGradient: wp.bool, out: Any):
    i = wp.tid()
    xi, R, mi, rhoi, ki = getParticle(query, i)
    pressure = wp.vec2d(wp.float64(0.0))
    offsets = wp.int32(1)
    if not useAdjacency:offsets = grid.numOffsets
    for o in range(offsets):
        begin = offset_t(0)
        count = wp.int32(0)
        if useAdjacency:
            begin = adjacency.neighborOffsets[i]
            count = adjacency.numNeighbors[i]
        else:
            first, count = checkOffset(i, query.positions, grid.numCells, grid.D,
                o, grid.cellOffsets, grid.hashTable, grid.cellTable,
                domain.periodicity, grid.qMin, grid.qMax, grid.hCell)
            begin = offset_t(first)
            if begin < 0:continue
        for n in range(count):
            j = wp.int32(0)
            if useAdjacency:j = wp.int32(adjacency.neighborList[begin+offset_t(n)])
            else:j = wp.int32(grid.sortIndex[begin+offset_t(n)])
            xj, hj, mj, rhoj, kj = getParticle(reference, j)
            if i == j or kj == 2:continue
            if cells and not ops.source_cell_pair(xi,cellPositions[j],R,cellOrigin,nx,ny,1):continue
            r = ops.pair_displacement(xi,xj,domain,stableDistance)
            if wp.dot(r,r) >= R*R:continue
            volume = mj/rhoj
            g = sphKernelGradient_ij(r,R,R,properties,domain)*volume
            if doubleGradient:
                rd=wp.vec2d(wp.float64(r[0]),wp.float64(r[1]))
                epsilon=wp.float64(1e-7)
                if wp.static(scalar_t==wp.float64):epsilon=wp.float64(1e-15)
                gd=wendland2_gradient64(rd,wp.float64(R),epsilon)*wp.float64(volume)
                if properties.calibrateNormalization:gd*=wp.float64(properties.normalizationCoefficient)
                coefficient=(wp.float64(pressures[i])+wp.float64(pressures[j]))/wp.float64(rhoi)
                pressure-=coefficient*gd
            elif doublePairs:
                coefficient = (wp.float64(pressures[i])+wp.float64(pressures[j]))/wp.float64(rhoi)
                pressure -= coefficient*wp.vec2d(wp.float64(g[0]),wp.float64(g[1]))
            else:
                pair = (pressures[i]+pressures[j])*g/rhoi
                pressure -= wp.vec2d(wp.float64(pair[0]),wp.float64(pair[1]))
    balanced = pressure+wp.vec2d(wp.float64(bodyForce[i][0]),wp.float64(bodyForce[i][1]))
    out[i] = vec2(scalar_t(balanced[0]),scalar_t(balanced[1]))


_SPEC = ops._spec(_pressure_balance,('pressures','bodyForce'),(ops._vector,),('doublePairs','doubleGradient'))


def pressure_balance(state,config,adjacency,body_force,mode,**cell_args):
    if mode not in ('sum64','pair64','gradient64'):raise ValueError('Unknown pressure-balance arithmetic')
    if mode=='gradient64' and (config.kernel!=KernelFunctions.Wendland2 or state.positions.shape[-1]!=2):
        raise ValueError('Gradient diagnostic requires 2D Wendland2')
    return launchOperator(_SPEC,ops.context(state,config,adjacency),pressures=state.pressures,
        bodyForce=body_force,doublePairs=mode=='pair64',doubleGradient=mode=='gradient64',**ops.cell_arguments(state,**cell_args))


def geometry_coordinates(problem,displacement,mode):
    from ..dualTime import positionCoordinates
    coords=positionCoordinates(problem,displacement)
    if mode=='source':return coords
    if mode!='float32' or coords.dtype!=torch.float64:
        raise ValueError('FP32 geometry-rounding diagnostic requires FP64 arithmetic')
    return coords.to(torch.float32).to(torch.float64)
