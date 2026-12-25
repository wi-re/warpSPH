"""Complete CRK gather sums with images of the existing gas neighbours."""

import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec1
from warpSPHCore.coreOperations._jvpCommon import buildAdjacencyOrGridState as gasAdjacency
from warpSPHCore.dataTypes.adjacency_t import adjacencyData, gridData
from warpSPHCore.kernels.gradient import sphGradient_
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.radiusSearch.grid_util import getIndexRange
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
def _reflected_gather(rows: fb.InteractionRows1D, i: int, kernel: int,
                      use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                      masses: wp.array(dtype=scalar_t), mass_weighted: bool, with_gradient: bool):
    count = scalar_t(0)
    gradient = scalar_t(0)
    h = rows.supports[i]
    for face in range(rows.points.shape[0]):
        wall = rows.points[face, 0][0]
        extent = rows.points[face, 1][0] - wall
        distance = rows.positions[i][0] - wall
        if not (wp.isfinite(extent) and extent != scalar_t(0) and distance * wp.sign(extent) <= scalar_t(0)):
            wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
            continue
        if wp.abs(distance) >= h:
            continue
        # The image is at least as far away as the original gas pair.
        # Core's row includes the self pair, whose image may contribute.
        for offset in range(num_offsets):
            first, size = getIndexRange(i, offset, use_adjacency, adjacency, grid, rows, rows.domain)
            if first < offset_t(0):
                continue
            for k in range(size):
                edge = first + offset_t(k)
                j = int(adjacency.neighborList[edge] if use_adjacency else grid.sortIndex[edge])
                active, r = reflectedSeparation(rows, i, j, face, h)
                if active:
                    weight = masses[j] if mass_weighted else scalar_t(1)
                    count += weight * sphKernel_(r, h, kernel)
                    if with_gradient:
                        gradient += wp.abs(sphGradient_(r, h, kernel)[0])
    return count, gradient


@wp.kernel(enable_backward=False)
def _complete_owen(rows: fb.InteractionRows1D, kernel: int,
                   use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                   masses: wp.array(dtype=scalar_t), value: wp.array(dtype=scalar_t),
                   gradient: wp.array(dtype=scalar_t)):
    i = wp.tid()
    if rows.status[0] != 0:
        return
    count, norm = _reflected_gather(rows, i, kernel, use_adjacency, adjacency, grid, num_offsets, masses, False, True)
    h = rows.supports[i]
    value[i] += h * count
    gradient[i] += h * h * norm


@wp.kernel(enable_backward=False)
def _complete_gather(rows: fb.InteractionRows1D, kernel: int,
                     use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                     masses: wp.array(dtype=scalar_t), mass_weighted: bool, result: wp.array(dtype=scalar_t)):
    i = wp.tid()
    if rows.status[0] != 0:
        return
    count, norm = _reflected_gather(rows, i, kernel, use_adjacency, adjacency, grid, num_offsets,
                                    masses, mass_weighted, False)
    result[i] += count


def completeReflectedOwen(state, domain, kernel, adjacency, continuation, value, gradient):
    inputs = (kernel.value, *gasAdjacency(adjacency, domain), state.masses)
    operation = (_complete_owen if domain.dim == 1
                 else {"discs": _complete_owen_2d, "polygons": _complete_owen_2d})
    if domain.dim == 2:
        inputs += (continuation.depth,)
    continuation.evaluate(state, domain, operation, inputs, (value, gradient))


def completeReflectedGather(state, domain, kernel, continuation, result, *, mass_weighted=False):
    inputs = (kernel.value, *continuation.gasViews, state.masses, mass_weighted)
    operation = (_complete_gather if domain.dim == 1
                 else {"discs": _complete_gather_2d, "polygons": _complete_gather_2d})
    if domain.dim == 2:
        inputs += (continuation.depth,)
    continuation.evaluate(state, domain, operation, inputs, (result,))
    return result


@wp.func
def reflectedDisplacement(geometry: fb.ImageGeometry, rows: fb.InteractionRows, j: int, support: scalar_t):
    image = fb.reflect_image(geometry, rows.positions[j], rows.domain)
    r = geometry.query - image.position
    return image.active and wp.dot(r, r) < support * support, r, image


@wp.func
def _reflected_gather_2d(rows: fb.InteractionRows, i: int, kernel: int,
                         use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                         masses: wp.array(dtype=scalar_t), mass_weighted: bool, with_gradient: bool,
                         depth: scalar_t):
    count = scalar_t(0)
    gradient = scalar_t(0)
    h = rows.supports[i]
    reach = h + depth
    for neighbor in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, neighbor)
        for image_index in range(fb.image_count(rows)):
            geometry = fb.image_geometry(rows, hit, image_index)
            if not geometry.active or geometry.distance >= reach:
                continue
            for offset in range(num_offsets):
                first, size = getIndexRange(i, offset, use_adjacency, adjacency, grid, rows, rows.domain)
                if first < offset_t(0):
                    continue
                for k in range(size):
                    edge = first + offset_t(k)
                    j = int(adjacency.neighborList[edge] if use_adjacency else grid.sortIndex[edge])
                    active, r, image = reflectedDisplacement(geometry, rows, j, h)
                    if active:
                        measure = image.jacobian * (masses[j] if mass_weighted else scalar_t(1))
                        count += measure * sphKernel_(r, h, kernel)
                        if with_gradient:
                            gradient += measure * wp.length(sphGradient_(r, h, kernel))
    return count, gradient


@wp.kernel(enable_backward=False)
def _complete_owen_2d(rows: fb.InteractionRows, kernel: int,
                      use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                      masses: wp.array(dtype=scalar_t), depth: wp.array(dtype=scalar_t),
                      value: wp.array(dtype=scalar_t),
                      gradient: wp.array(dtype=scalar_t)):
    i = wp.tid()
    count, norm = _reflected_gather_2d(
        rows, i, kernel, use_adjacency, adjacency, grid, num_offsets, masses, False, True, depth[0])
    h = rows.supports[i]
    if count > scalar_t(0):
        value[i] = wp.sqrt(value[i] * value[i] + (h * h) * count)
    if norm > scalar_t(0):
        gradient[i] = wp.sqrt(gradient[i] * gradient[i] + (h * h * h) * norm)


@wp.kernel(enable_backward=False)
def _complete_gather_2d(rows: fb.InteractionRows, kernel: int,
                        use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
                        masses: wp.array(dtype=scalar_t), mass_weighted: bool, depth: wp.array(dtype=scalar_t),
                        result: wp.array(dtype=scalar_t)):
    i = wp.tid()
    count, norm = _reflected_gather_2d(
        rows, i, kernel, use_adjacency, adjacency, grid, num_offsets, masses, mass_weighted, False, depth[0])
    result[i] += count
