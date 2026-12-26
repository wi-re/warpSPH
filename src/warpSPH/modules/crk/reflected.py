"""Shared particle sums over images of the existing gas neighbours."""

from typing import Any

import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec1, vec2
from warpSPHCore import SupportScheme
from warpSPHCore.coreOperations._jvpCommon import buildAdjacencyOrGridState as gasAdjacency
from warpSPHCore.dataTypes.adjacency_t import adjacencyData, gridData
from warpSPHCore.dataTypes.kernelState_t import kernelState
from warpSPHCore.kernels.gradient import sphGradient_, sphKernelGradient_ij
from warpSPHCore.kernels.kernel import sphKernel_, sphKernel_ij
from warpSPHCore.radiusSearch.grid_util import getIndexRange
from warpSPHCore.util.support import computePairwiseSupport
from warpSPHCore.wp_type_config import offset_t, scalar_t


@wp.func
def reflectedSeparation(rows: fb.InteractionRows1D, i: int, j: int, face: int, support: scalar_t):
    """Active image and signed query minus image displacement at one face."""
    wall = rows.points[face, 0][0]
    extent = rows.points[face, 1][0] - wall
    normal = wp.sign(extent)
    query = rows.positions[i][0] - wall
    donor = rows.positions[j][0] - wall
    r = vec1(query + donor)
    if not (wp.isfinite(extent) and extent != scalar_t(0) and query * normal <= scalar_t(0)
            and donor * normal <= scalar_t(0)):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
        return False, r
    if wp.abs(r[0]) >= support:
        return False, r
    if wp.abs(donor) > wp.abs(extent):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
        return False, r
    return True, r


@wp.func
def reflectedDisplacement(geometry: fb.ImageGeometry, rows: fb.InteractionRows, j: int, support: scalar_t):
    image = fb.reflect_image(geometry, rows.positions[j], rows.domain)
    r = geometry.query - image.position
    return image.active and wp.dot(r, r) < support * support, r, image


@wp.func
def reflectedImageCount(rows: fb.InteractionRows1D, i: int) -> int:
    if rows.status[0] != 0:
        return 0
    # Each interval has one face. Checking them all also detects a centre
    # inside the solid even if its physical support misses the interface.
    return rows.points.shape[0]


@wp.func
def reflectedImageCount(rows: fb.InteractionRows, i: int) -> int:
    return fb.interaction_count(rows, i) * fb.image_count(rows)


@wp.func
def reflectedImageGeometry(rows: fb.InteractionRows1D, i: int, slot: int,
                           reach: scalar_t, depth: scalar_t):
    wall = rows.points[slot, 0][0]
    extent = rows.points[slot, 1][0] - wall
    distance = rows.positions[i][0] - wall
    if not (wp.isfinite(extent) and extent != scalar_t(0) and distance * wp.sign(extent) <= scalar_t(0)):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
        return False, slot
    return reach < scalar_t(0) or wp.abs(distance) < reach, slot


@wp.func
def reflectedImageGeometry(rows: fb.InteractionRows, i: int, slot: int,
                           reach: scalar_t, depth: scalar_t):
    maps = fb.image_count(rows)
    hit = fb.element_interaction(rows, i, slot // maps)
    geometry = fb.image_geometry(rows, hit, slot % maps)
    return geometry.active and (reach < scalar_t(0) or geometry.distance < reach + depth), geometry


@wp.func
def reflectedPair(rows: fb.InteractionRows1D, i: int, j: int, face: int,
                  support: scalar_t, depth: scalar_t):
    active, r = reflectedSeparation(rows, i, j, face, support)
    return active, r, scalar_t(1), face


@wp.func
def reflectedPair(rows: fb.InteractionRows, i: int, j: int, geometry: fb.ImageGeometry,
                  support: scalar_t, depth: scalar_t):
    if geometry.distance >= support + depth:
        return False, vec2(scalar_t(0)), scalar_t(0), fb.ReflectedImage()
    active, r, image = reflectedDisplacement(geometry, rows, j, support)
    return active, r, image.jacobian, image


@wp.func
def slipVelocity(relative: vec2, normal: vec2, second_normal: vec2):
    reflected = relative - (scalar_t(2) * wp.dot(relative, normal)) * normal
    return reflected - (scalar_t(2) * wp.dot(reflected, second_normal)) * second_normal


@wp.func
def _imageVelocity(rows: fb.InteractionRows1D, face: int, image: int, j: int,
                   velocities: wp.array2d(dtype=scalar_t), body_velocities: wp.array2d(dtype=scalar_t)):
    wall = body_velocities[rows.body_rows[face], 0]
    return vec1(wall - (velocities[j, 0] - wall))


@wp.func
def _imageVelocity(rows: fb.InteractionRows, geometry: fb.ImageGeometry, image: fb.ReflectedImage, j: int,
                   velocities: wp.array2d(dtype=scalar_t), body_velocities: wp.array2d(dtype=scalar_t)):
    wall = vec2(body_velocities[geometry.body, 0], body_velocities[geometry.body, 1])
    donor = vec2(velocities[j, 0], velocities[j, 1])
    return wall + slipVelocity(donor - wall, image.normal, image.second_normal)


@wp.func
def _gradientNorm(gradient: vec1) -> scalar_t:
    return wp.abs(gradient[0])


@wp.func
def _gradientNorm(gradient: vec2) -> scalar_t:
    return wp.length(gradient)


@wp.func
def _reflected_gather(rows: Any, i: int, props: kernelState,
                      use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                      masses: wp.array(dtype=scalar_t), mass_weighted: bool, with_gradient: bool,
                      depth: scalar_t):
    count = scalar_t(0)
    gradient = scalar_t(0)
    h = rows.supports[i]
    # Other support modes can reach the wall on a donor's support.
    reach = h if props.supportMode == wp.static(SupportScheme.Gather.value) else scalar_t(-1)
    for slot in range(reflectedImageCount(rows, i)):
        active, geometry = reflectedImageGeometry(rows, i, slot, reach, depth)
        if not active:
            continue
        for offset in range(num_offsets):
            first, size = getIndexRange(i, offset, use_adjacency, adjacency, grid, rows, rows.domain)
            if first < offset_t(0):
                continue
            for k in range(size):
                edge = first + offset_t(k)
                j = int(adjacency.neighborList[edge] if use_adjacency else grid.sortIndex[edge])
                hj = rows.supports[j]
                support = computePairwiseSupport(h, hj, props.supportMode)
                active, r, measure, image = reflectedPair(rows, i, j, geometry, support, depth)
                if active:
                    weight = measure * (masses[j] if mass_weighted else scalar_t(1))
                    count += weight * sphKernel_ij(r, h, hj, props, rows.domain)
                    if with_gradient:
                        gradient += weight * _gradientNorm(sphGradient_(r, h, props.kernelFunction))
    return count, gradient


@wp.func
def _kernelProperties(kernel: int, mode: wp.uint32) -> kernelState:
    props = kernelState()
    props.kernelFunction = kernel
    props.supportMode = mode
    return props


@wp.kernel(enable_backward=False)
def _complete_owen(rows: Any, kernel: int,
                   use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                   masses: wp.array(dtype=scalar_t), depth: wp.array(dtype=scalar_t),
                   value: wp.array(dtype=scalar_t), gradient: wp.array(dtype=scalar_t)):
    i = wp.tid()
    position = rows.positions[i]
    penetration = scalar_t(0)
    if wp.static(len(position) == 2):
        penetration = depth[0]
    props = _kernelProperties(kernel, wp.uint32(wp.static(SupportScheme.Gather.value)))
    count, norm = _reflected_gather(rows, i, props, use_adjacency, adjacency, grid, num_offsets,
                                    masses, False, True, penetration)
    h = rows.supports[i]
    if wp.static(len(position) == 1):
        if rows.status[0] == 0:
            value[i] += h * count
            gradient[i] += h * h * norm
    else:
        if count > scalar_t(0):
            value[i] = wp.sqrt(value[i] * value[i] + (h * h) * count)
        if norm > scalar_t(0):
            gradient[i] = wp.sqrt(gradient[i] * gradient[i] + (h * h * h) * norm)


@wp.kernel(enable_backward=False)
def _complete_gather(rows: Any, kernel: int, mode: wp.uint32,
                     use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                     masses: wp.array(dtype=scalar_t), mass_weighted: bool, depth: wp.array(dtype=scalar_t),
                     result: wp.array(dtype=scalar_t)):
    i = wp.tid()
    position = rows.positions[i]
    penetration = scalar_t(0)
    if wp.static(len(position) == 2):
        penetration = depth[0]
    props = _kernelProperties(kernel, mode)
    count, norm = _reflected_gather(rows, i, props, use_adjacency, adjacency, grid, num_offsets,
                                    masses, mass_weighted, False, penetration)
    result[i] += count


@wp.kernel(enable_backward=False)
def _complete_divergence(rows: Any, kernel: int,
                         use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                         masses: wp.array(dtype=scalar_t), densities: wp.array(dtype=scalar_t),
                         velocities: wp.array2d(dtype=scalar_t), body_velocities: wp.array2d(dtype=scalar_t),
                         depth: wp.array(dtype=scalar_t), divergence: wp.array(dtype=scalar_t)):
    i = wp.tid()
    position = rows.positions[i]
    hi = rows.supports[i]
    penetration = scalar_t(0)
    if wp.static(len(position) == 1):
        velocity = vec1(velocities[i, 0])
    else:
        penetration = depth[0]
        velocity = vec2(velocities[i, 0], velocities[i, 1])
    props = _kernelProperties(kernel, wp.uint32(wp.static(SupportScheme.SuperSymmetric.value)))
    total = scalar_t(0)
    for slot in range(reflectedImageCount(rows, i)):
        active, geometry = reflectedImageGeometry(rows, i, slot, scalar_t(-1), penetration)
        if not active:
            continue
        for offset in range(num_offsets):
            first, size = getIndexRange(i, offset, use_adjacency, adjacency, grid, rows, rows.domain)
            if first < offset_t(0):
                continue
            for k in range(size):
                edge = first + offset_t(k)
                j = int(adjacency.neighborList[edge] if use_adjacency else grid.sortIndex[edge])
                hj = rows.supports[j]
                active, r, measure, image = reflectedPair(rows, i, j, geometry, wp.max(hi, hj), penetration)
                if active:
                    gradient = sphKernelGradient_ij(r, hi, hj, props, rows.domain)
                    delta = _imageVelocity(rows, geometry, image, j, velocities, body_velocities) - velocity
                    total += wp.dot(delta, gradient) * (measure * masses[j] / densities[i])
    divergence[i] += total


def completeReflectedOwen(state, domain, kernel, adjacency, continuation, value, gradient):
    inputs = (kernel.value, *gasAdjacency(adjacency, domain), state.masses, continuation.depth)
    continuation.evaluate(state, domain, dict.fromkeys(continuation.adjacencies, _complete_owen),
                          inputs, (value, gradient))


def completeReflectedGather(state, domain, kernel, continuation, result, *, mass_weighted=False,
                            supportMode=SupportScheme.Gather):
    inputs = (kernel.value, wp.uint32(supportMode.value), *continuation.gasViews, state.masses,
              mass_weighted, continuation.depth)
    continuation.evaluate(state, domain, dict.fromkeys(continuation.adjacencies, _complete_gather),
                          inputs, (result,))
    return result


def completeReflectedDivergence(state, domain, kernel, continuation, divergence):
    inputs = (kernel.value, *continuation.gasViews, state.masses, state.densities,
              state.velocities, state.bodyVelocities, continuation.depth)
    continuation.evaluate(state, domain, dict.fromkeys(continuation.adjacencies, _complete_divergence),
                          inputs, (divergence,))
