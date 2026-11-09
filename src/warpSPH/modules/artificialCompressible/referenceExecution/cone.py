"""Explicit source cone and isolated Q1a normalized/collinear-angle repair."""
from ..pairGeometry import pair_displacement
from typing import Any
from dataclasses import replace
import warp as wp
from warpSPHCore import *
from warpSPHCore.type_config import offset_t
from warpSPH.modules.artificialCompressible import dyngpusphShifting as shift
vec2=shift.vec2

@wp.func
def source_normalize(v:vec2):
    inv=scalar_t(1.0)/wp.sqrt(wp.dot(v,v))
    return v*inv

@wp.func
def normalized_direction(v:vec2):
    # Scale before squaring so finite tiny/large normals remain meaningful.
    out=vec2(scalar_t(0.0))
    if wp.isfinite(v[0]) and wp.isfinite(v[1]):
        scale=wp.max(wp.abs(v[0]),wp.abs(v[1]))
        if scale>scalar_t(0.0):
            scaled=v/scale
            out=scaled/wp.sqrt(wp.dot(scaled,scaled))
    return out

@wp.func
def cone_contains(cosine:scalar_t,normalized:wp.bool):
    hit=wp.bool(False)
    if normalized:
        hit=wp.acos(wp.clamp(cosine,scalar_t(-1.0),scalar_t(1.0)))<scalar_t(.7853981633974483)
    elif wp.abs(cosine)<scalar_t(1.0):
        hit=wp.acos(cosine)<scalar_t(.7853981633974483)
    return hit

@wp.kernel
def _surface_cone_source_arithmetic(query: Any, reference: Any, domain: domainData,
            useAdjacency: wp.bool, adjacency: adjacencyData, grid: gridData,
            correction: Any, properties: kernelState, lambdas: Any, normals: Any, cellPositions: Any, normalizedAngles:wp.bool, sourceCells:wp.bool, stableDistance:wp.bool, outEdge: Any):
    i = wp.tid()
    xi, R, mi, rhoi, ki = getParticle(query, i)
    outEdge[i] = scalar_t(0.0)
    if ki != 0 or lambdas[i] > scalar_t(.75):
        return
    outEdge[i] = scalar_t(1.0)
    if lambdas[i] < scalar_t(.2):
        return
    normal = source_normalize(normals[i])
    if normalizedAngles:
        normal=normalized_direction(normals[i])
    offsets = wp.int32(1)
    if not useAdjacency:
        offsets = grid.numOffsets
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
            if begin < 0:
                continue
        for n in range(count):
            j = wp.int32(0)
            if useAdjacency:
                j = wp.int32(adjacency.neighborList[begin+offset_t(n)])
            else:
                j = wp.int32(grid.sortIndex[begin+offset_t(n)])
            xj, hj, mj, rhoj, kj = getParticle(reference, j)
            if i == j or kj == 2:
                continue
            if sourceCells and not shift.source_cell_pair(xi,cellPositions[j],R,vec2(scalar_t(-.05),scalar_t(-.05)),1024,512,1):
                continue
            r = pair_displacement(xi,xj,domain,stableDistance)
            distance = wp.length(r)
            # Supplied detectSurfaceCell's outer test makes its tube branch
            # unreachable. Exact +/-1 cosine is excluded by the CUDA source.
            scanL = R/scalar_t(4.0)
            if wp.dot(r,r) < scanL*scanL and distance > scalar_t(.0005)*R:
                direction=source_normalize(-r)
                if normalizedAngles:
                    direction=normalized_direction(-r)
                cosine=wp.dot(normal,direction)
                if cone_contains(cosine,normalizedAngles):
                    outEdge[i]=scalar_t(0.0)

from warpSPH.modules.artificialCompressible import dyngpusphOperators as ops
from warpSPHCore.autograd import launchOperator as launch_operator

CONE_SPEC = replace(ops._CONE_SPEC, kernel=_surface_cone_source_arithmetic,
    extras=ops._CONE_SPEC.extras+(ExtraSpec('cellPositions',ExtraKind.TENSOR),ExtraSpec('normalizedAngles',ExtraKind.SCALAR),ExtraSpec('sourceCells',ExtraKind.SCALAR),ExtraSpec('stableDistance',ExtraKind.SCALAR)))

def raw_surface(state, config, adjacency, lambdas, normals, *, cell_positions, normalized_angles=False, source_cells=True,stable_distance=False):
    return launch_operator(CONE_SPEC, ops.context(state,config,adjacency),
        lambdas=lambdas,normals=normals,cellPositions=cell_positions,normalizedAngles=normalized_angles,sourceCells=source_cells,stableDistance=stable_distance)
