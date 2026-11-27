"""Historical constant-pressure residual for fixed compact periodic delta walls."""
from functools import lru_cache

import warp as wp


@lru_cache(None)
def kernels(real, tiled):
    from warpSPHCore import KernelFunctions
    from warpSPHCore.kernels.gradient import sphGradient_2D
    from warpSPHCore.math.wp_distance import _modulo_distance_value
    from warpSPHCore.type_config import index_t, offset_t

    vec = wp.vec2 if real == wp.float32 else wp.vec2d

    @wp.kernel(module='unique', enable_backward=False)
    def correct(x: wp.array2d(dtype=real), h: wp.array(dtype=real),
                mass: wp.array(dtype=real), rho: wp.array(dtype=real),
                p: wp.array(dtype=real), pressure_sign: wp.array(dtype=real),
                surface: wp.array(dtype=int), kinds: wp.array(dtype=int),
                js: wp.array(dtype=index_t), offsets: wp.array(dtype=offset_t),
                counts: wp.array(dtype=int), low: wp.array(dtype=real), high: wp.array(dtype=real),
                wall_gradient: wp.array2d(dtype=real), wall_pressure: wp.array2d(dtype=real),
                acceleration: wp.array2d(dtype=real)):
        i = wp.tid()
        residual = vec(real(0))
        if surface[i] == 0 and kinds[i] == 0:
            fluid_pressure_scale = (real(1) + pressure_sign[i]) * p[i]
            fluid_gradient = vec(real(0))
            if fluid_pressure_scale != real(0):
                for row in range(counts[i]):
                    j = js[offsets[i] + row]
                    if kinds[j] == 0:
                        dx = _modulo_distance_value(x[i,0], x[j,0], True, low[0], high[0])
                        dy = _modulo_distance_value(x[i,1], x[j,1], True, low[1], high[1])
                        g = sphGradient_2D(vec(dx, dy), h[i], wp.static(KernelFunctions.Wendland2.value))
                        fluid_gradient += (mass[j] / rho[j]) * g
            wall_scale = wp.max(p[i], real(0)) + pressure_sign[i] * p[i]
            g = vec(wall_gradient[i,0], wall_gradient[i,1])
            residual = (fluid_pressure_scale * fluid_gradient + wall_scale * g) / rho[i]
        acceleration[i,0] += wall_pressure[i,0] + residual[0]
        acceleration[i,1] += wall_pressure[i,1] + residual[1]

    @wp.kernel(module='unique', enable_backward=False)
    def pressure_partials(p: wp.array(dtype=real), kinds: wp.array(dtype=int),
                          work: wp.array3d(dtype=real)):
        group, lane = wp.tid()
        width = wp.block_dim() if wp.static(tiled) else 1
        total, error, count = real(0), real(0), real(0)
        for i in range(group*width+lane, p.shape[0], work.shape[1]*width):
            if kinds[i] == 0:
                term = p[i] - error
                updated = total + term
                error = (updated-total) - term
                total = updated
                count += real(1)
        if wp.static(tiled):
            total = wp.tile_sum(wp.tile(total))[0]
            count = wp.tile_sum(wp.tile(count))[0]
        if lane == 0:
            work[0,group,0] = total
            work[0,group,1] = count

    @wp.kernel(module='unique', enable_backward=False)
    def pressure_mean(work: wp.array3d(dtype=real), mean: wp.array(dtype=real)):
        total, count = real(0), real(0)
        for i in range(work.shape[1]):
            total += work[0,i,0]
            count += work[0,i,1]
        mean[0] = total / wp.max(count, real(1))

    wp.set_module_options({'fuse_fp': False}, module=pressure_partials.module)
    return correct, pressure_partials, pressure_mean


def apply_consistency(wall, state, adjacency, switch, boundary, acceleration):
    from warpSPHCore import AdjacencyList
    from .fluxbridgeDevice import _stream

    if (not wall._compact_periodic or not isinstance(adjacency, AdjacencyList)
            or adjacency.numRows != wall.n or adjacency.numCols != wall.n):
        raise NotImplementedError('Pressure consistency requires the fixed compact periodic wall and fluid CSR')
    with _stream(state):
        gradient = wall.gradient(wall.wm)
        correct, _, _ = kernels(wall.k.real, wall.device.is_cuda)
        fields = (state.positions, state.supports, state.masses, state.densities, state.pressures, switch,
                  state.surfaceIndicators, state.kinds, adjacency.paddedJ,
                  adjacency.edgeOffsets, adjacency.numNeighbors)
        wp.launch(correct, wall.n, inputs=[*[wp.from_torch(f, requires_grad=False) for f in fields],
            wall.search.qmin, wall.search.qmax, wp.from_torch(gradient, requires_grad=False),
            wp.from_torch(boundary, requires_grad=False), wp.from_torch(acceleration, requires_grad=False)],
            device=wall.device)
    return acceleration
