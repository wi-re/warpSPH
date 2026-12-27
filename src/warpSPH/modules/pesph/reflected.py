"""Reflected donor contributions to the existing pressure-volume sums."""

from typing import Any

import warp as wp
from warpSPHCore.dataTypes.adjacency_t import adjacencyData, gridData
from warpSPHCore.kernels.gradH import sphKernelDkDh_
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.radiusSearch.grid_util import getIndexRange
from warpSPHCore.wp_type_config import offset_t, scalar_t

from ..crk.reflected import gasAdjacency, reflectedImageCount, reflectedImageGeometry, reflectedPair


@wp.kernel(enable_backward=False)
def _add_reflected_pressure_sums(
    rows: Any, kernel: int, depth: wp.array(dtype=scalar_t),
    use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
    masses: wp.array(dtype=scalar_t), weights: wp.array(dtype=scalar_t),
    number_density: wp.array(dtype=scalar_t), number_derivative: wp.array(dtype=scalar_t),
    weighted_sum: wp.array(dtype=scalar_t), weighted_derivative: wp.array(dtype=scalar_t),
    mass_density: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    if rows.status[0] != 0:
        return
    h = rows.supports[i]
    position = rows.positions[i]
    penetration = scalar_t(0)
    if wp.static(len(position) == 2):
        penetration = depth[0]
    n = scalar_t(0)
    dn = scalar_t(0)
    y = scalar_t(0)
    dy = scalar_t(0)
    rho = scalar_t(0)
    for slot in range(reflectedImageCount(rows, i)):
        visit, geometry = reflectedImageGeometry(rows, i, slot, h, penetration)
        if not visit:
            continue
        for offset in range(num_offsets):
            begin, count = getIndexRange(i, offset, use_adjacency, adjacency, grid, rows, rows.domain)
            if begin < offset_t(0):
                continue
            for k in range(count):
                edge = begin + offset_t(k)
                j = int(adjacency.neighborList[edge] if use_adjacency else grid.sortIndex[edge])
                active, displacement, measure, _ = reflectedPair(rows, i, j, geometry, h, penetration)
                if active:
                    w = measure * sphKernel_(displacement, h, kernel)
                    dw = measure * sphKernelDkDh_(displacement, h, kernel)
                    n += w
                    dn += dw
                    if weights:
                        y += weights[j] * w
                        dy += weights[j] * dw
                        rho += masses[j] * w
    number_density[i] += n
    number_derivative[i] += dn
    if weights:
        weighted_sum[i] += y
        weighted_derivative[i] += dy
        mass_density[i] += rho


def completeReflectedPressureSums(state, config, adjacency, continuation, sums, *, weights):
    operations = dict.fromkeys(continuation.adjacencies, _add_reflected_pressure_sums)
    continuation.evaluate(
        state, config.domain, operations,
        (config.kernel.value, continuation.depth,
         *gasAdjacency(adjacency, config.domain), state.masses, weights),
        (sums.numberDensity, sums.numberSupportDerivative, sums.weightedSum,
         sums.weightedSupportDerivative, sums.massDensity),
    )
