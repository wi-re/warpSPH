"""Michel's fixed-obstacle ghost velocity and maximum directional speed."""
from functools import lru_cache

import warp as wp


@lru_cache(None)
def obstacle_characteristic(precision, shape, free_slip):
    from warpSPHBoundaries.fluxbridge._disc_circle import circle_functions
    from warpSPHBoundaries.fluxbridge._triangle_sector import functions

    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    @wp.func
    def ghost_difference(i: int, velocity: wp.array2d(dtype=real), moments: wp.array2d(dtype=real)):
        # The historical fixed obstacle uses the integrated wall-gradient
        # direction. At a square corner it can differ from the closest face.
        n = wp.normalize(vec(moments[i, 1], moments[i, 2], real(0)))
        v = vec(velocity[i, 0], velocity[i, 1], real(0))
        vn = wp.dot(v, n)*n
        if wp.static(free_slip):
            return -real(2)*vn
        return -real(2)*v+vn

    if shape == 'disk':
        disc_speed = circle_functions(precision).directional_speed

        @wp.kernel(module='unique', enable_backward=False)
        def disk(q: wp.array(dtype=vec), v: wp.array2d(dtype=real), h: wp.array(dtype=real),
                 moments: wp.array2d(dtype=real), near: wp.array(dtype=bool), max_h: real,
                 centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                 generation: wp.array(dtype=wp.int64), status: wp.array(dtype=int), out: wp.array(dtype=real)):
            i = wp.tid()
            if status[0] != 0 or generation[0] != wp.int64(1) or h[i] > max_h:
                out[i] = real(wp.nan)
            elif near[i]:
                rel = ghost_difference(i, v, moments)
                out[i] = wp.max(out[i], disc_speed(q[i], centers[0], radii[0], h[i], rel))
        return disk

    if shape != 'square':
        raise ValueError('A fixed obstacle characteristic requires a disk or square')
    tri = functions(precision)
    point = tri.vec
    extreme = tri.direction_extreme

    @wp.kernel(module='unique', enable_backward=False)
    def square(q: wp.array(dtype=vec), v: wp.array2d(dtype=real), h: wp.array(dtype=real),
               moments: wp.array2d(dtype=real), near: wp.array(dtype=bool), max_h: real,
               facets: wp.array2d(dtype=vec), generation: wp.array(dtype=wp.int64),
               status: wp.array(dtype=int), out: wp.array(dtype=real)):
        i = wp.tid()
        if status[0] != 0 or generation[0] != wp.int64(1) or h[i] > max_h:
            out[i] = real(wp.nan)
        elif near[i]:
            relative = ghost_difference(i, v, moments)
            direction = point(relative[0], relative[1])
            position = point(q[i][0], q[i][1])
            # The two triangles exactly partition the authored occupied square.
            # Their union's directional supremum is the larger of the two.
            a = point(facets[0, 0][0], facets[0, 0][1])
            b = point(facets[1, 0][0], facets[1, 0][1])
            c = point(facets[2, 0][0], facets[2, 0][1])
            d = point(facets[3, 0][0], facets[3, 0][1])
            factor = wp.max(extreme(a, b, c, position, h[i], direction),
                            extreme(a, c, d, position, h[i], direction))
            out[i] = wp.max(out[i], wp.length(relative)*factor)
    return square
