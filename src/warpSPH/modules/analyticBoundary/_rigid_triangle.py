"""Rigid triangle wall terms on shared world-space adjacency."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._fluxbridge_triangle import kernels as triangle_kernels


@lru_cache(None)
def kernels(precision):
    from warpSPHBoundaries.fluxbridge._device_polygon import closest_contact_function
    from warpSPHCore.math.wp_distance import project_mod

    k = triangle_kernels(precision, 4)
    real, vec, vec3 = k.real, k.vec, k.vec3
    pressure_terms = k.api.pressure_terms
    coefficients, normalization = k.coefficients, k.normalization
    pair = k.pair
    closest = closest_contact_function(precision, True, False, ranged=True)

    @wp.kernel(module='unique', enable_backward=False)
    def controls(motion: wp.array2d(dtype=real),
                 lo: wp.array(dtype=real), hi: wp.array(dtype=real), periodic: wp.array(dtype=bool),
                 centers: wp.array2d(dtype=real), velocities: wp.array2d(dtype=real),
                 angles: wp.array(dtype=real), spins: wp.array(dtype=real)):
        body = wp.tid()
        for axis in range(2):
            value = real(motion[body,axis])
            if periodic[axis]:
                value = project_mod(value, lo[axis], hi[axis])
            centers[body, axis] = value
            velocities[body, axis] = motion[body,axis+3]
        angles[body] = motion[body,2]
        spins[body] = motion[body,5]

    @wp.kernel(module='unique', enable_backward=False)
    def pose(local: wp.array3d(dtype=real), owners: wp.array(dtype=int),
             centers: wp.array2d(dtype=real), angles: wp.array(dtype=real), world: wp.array3d(dtype=real)):
        e, j = wp.tid()
        b = owners[e]
        c, s = wp.cos(angles[b]), wp.sin(angles[b])
        x, y = local[e,j,0], local[e,j,1]
        world[e,j,0] = centers[b,0] + c*x - s*y
        world[e,j,1] = centers[b,1] + s*x + c*y

    @wp.kernel(module='unique', enable_backward=False)
    def side_indices(sides: wp.array(dtype=int), first_triangle: int, out: wp.array(dtype=int)):
        i = wp.tid()
        out[i] = 3*first_triangle + sides[i]

    @wp.kernel(module='unique', enable_backward=False)
    def contacts(positions: wp.array(dtype=vec3), supports: wp.array(dtype=real), offsets: wp.array(dtype=int), elements: wp.array(dtype=int),
                 shifts: wp.array(dtype=vec3), owners: wp.array(dtype=int), facets: wp.array2d(dtype=vec3),
                 sides: wp.array(dtype=int), pivots: wp.array(dtype=int), side_offsets: wp.array(dtype=int),
                 distance: wp.array(dtype=real), normals: wp.array(dtype=vec3), feature: wp.array(dtype=int),
                 contact_body: wp.array(dtype=int), contact_shift: wp.array(dtype=vec3), status: wp.array(dtype=int)):
        q = wp.tid()
        body, side = int(-1), int(-1)
        best = real(wp.inf)
        normal = vec3(real(0))
        image = vec3(real(0))
        if status[0] == 0:
            first = offsets[q]
            end = offsets[q+1]
            while first < end:
                b = owners[elements[first]]
                stop = first + 1
                while stop < end and owners[elements[stop]] == b:
                    stop += 1
                for j in range(first, stop):
                    shift = shifts[j]
                    new_image = bool(True)
                    for prior in range(first, j):
                        if shifts[prior] == shift:
                            new_image = False
                            break
                    if new_image:
                        d, n, e, unused = closest(positions[q]-shift, facets, sides,
                            pivots, False, True, side_offsets[b], side_offsets[b+1])
                        if e >= 0 and wp.abs(d) < wp.abs(best):
                            body, side, best, normal, image = b, e, d, n, shift
                first = stop
        distance[q] = best if body >= 0 else supports[q]
        normals[q] = normal
        feature[q] = side
        contact_body[q] = body
        contact_shift[q] = image

    @wp.kernel(module='unique', enable_backward=False)
    def rhs(vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3),
            supports: wp.array(dtype=real), offsets: wp.array(dtype=int), elements: wp.array(dtype=int),
            shifts: wp.array(dtype=vec3), owners: wp.array(dtype=int), centers: wp.array2d(dtype=real),
            linear: wp.array2d(dtype=real), spin: wp.array(dtype=real),
            p: wp.array(dtype=real), rho: wp.array(dtype=real), mass: wp.array(dtype=real),
            velocity: wp.array2d(dtype=real), kinds: wp.array(dtype=int), surface: wp.array(dtype=int),
            gravity: vec, direction: wp.array(dtype=real), magnitude: real, rho0: real, packing: real, out: wp.array2d(dtype=real), rate: wp.array(dtype=real),
            loads: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        q = wp.tid()
        acceleration = vec(real(0))
        continuity = real(0)
        if status[0] == 0 and kinds[q] == 0:
            start = offsets[q]
            stop = offsets[q+1]
            if direction.shape[0]:
                gravity += magnitude*vec(direction[0],direction[1])
            pp = wp.max(p[q], real(0))
            sign = real(-1)
            if p[q] >= real(0) or surface[q] == 1:
                sign = real(1)
            while start < stop:
                b = owners[elements[start]]
                G, A = vec(real(0)), vec(real(0))
                momentG, momentA = real(0), real(0)
                i = start
                while i < stop and owners[elements[i]] == b:
                    a, u, c, x = pair(vertices, positions, shifts, q, elements[i], i)
                    g, hydro = pressure_terms(a, u, c, x, supports[q], rho0*gravity, coefficients, normalization)
                    g *= packing
                    hydro *= packing
                    G += g
                    A += hydro
                    rx, ry = x[0]-centers[b,0], x[1]-centers[b,1]
                    momentG += rx*g[1] - ry*g[0]
                    momentA += rx*hydro[1] - ry*hydro[0]
                    # Across a radial kernel, the offset part of rigid velocity
                    # is perpendicular to its gradient. Use the query lever.
                    continuity += (velocity[q,0]-linear[b,0]+spin[b]*ry)*g[0]
                    continuity += (velocity[q,1]-linear[b,1]-spin[b]*rx)*g[1]
                    i += 1
                eps = real(1.e-5)*packing/supports[q]
                normal = wp.dot(A,G)/wp.max(wp.dot(G,G),eps*eps)
                factor = pp+sign*p[q]-wp.min(wp.min(normal,real(0))+pp,real(0))
                contribution = (factor*G+A)/rho[q]
                acceleration -= contribution
                wp.atomic_add(loads,b,0,mass[q]*contribution[0])
                wp.atomic_add(loads,b,1,mass[q]*contribution[1])
                wp.atomic_add(loads,b,2,mass[q]*(factor*momentG+momentA)/rho[q])
                start = i
        elif status[0] != 0:
            acceleration = vec(real(wp.nan))
            continuity = real(wp.nan)
        out[q,0] = acceleration[0]
        out[q,1] = acceleration[1]
        rate[q] = real(2)*rho[q]*continuity

    return SimpleNamespace(**locals())
