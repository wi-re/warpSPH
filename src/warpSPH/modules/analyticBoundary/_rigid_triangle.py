"""Planar rigid-frame kinematics and physical pressure assembly."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

@lru_cache(None)
def kernels(precision):
    from warpSPHCore.math.wp_distance import project_mod

    real = getattr(wp, precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d

    @wp.kernel(module='unique', enable_backward=False)
    def controls(pose: wp.array2d(dtype=real), velocity: wp.array2d(dtype=real),
                 lo: wp.array(dtype=real), hi: wp.array(dtype=real), periodic: wp.array(dtype=bool),
                 centers: wp.array2d(dtype=real), velocities: wp.array2d(dtype=real),
                 spins: wp.array(dtype=real),
                 rotations: wp.array3d(dtype=real)):
        body = wp.tid()
        for axis in range(2):
            value = pose[body,axis]
            if periodic[axis]:
                value = project_mod(value, lo[axis], hi[axis])
            centers[body, axis] = value
            velocities[body, axis] = velocity[body,axis]
        angle = pose[body,2]
        spins[body] = velocity[body,2]
        c, s = wp.cos(angle), wp.sin(angle)
        rotations[body,0,0] = c
        rotations[body,0,1] = -s
        rotations[body,1,0] = s
        rotations[body,1,1] = c

    @wp.kernel(module='unique', enable_backward=False)
    def affine_direction(gravity: vec, direction: wp.array(dtype=real), magnitude: real,
                         rho0: real, out: wp.array(dtype=real)):
        if direction.shape[0]:
            gravity += magnitude*vec(direction[0],direction[1])
        out[0] = rho0*gravity[0]
        out[1] = rho0*gravity[1]

    @wp.kernel(module='unique', enable_backward=False)
    def rhs(moments: wp.array2d(dtype=real), first: int, body: int, supports: wp.array(dtype=real),
            linear: wp.array2d(dtype=real), spin: wp.array(dtype=real),
            p: wp.array(dtype=real), rho: wp.array(dtype=real), mass: wp.array(dtype=real),
            velocity: wp.array2d(dtype=real), kinds: wp.array(dtype=int), surface: wp.array(dtype=int),
            wall_packing: wp.array(dtype=real), out: wp.array2d(dtype=real), rate: wp.array(dtype=real),
            loads: wp.array2d(dtype=real), moment_status: wp.array(dtype=int), status: wp.array(dtype=int)):
        row = wp.tid()
        q = first+row
        if moment_status[0] != 0:
            if row == 0:
                wp.atomic_max(status,0,moment_status[0])
            return
        if status[0] != 0 or kinds[q] != 0:
            return
        G = vec(moments[row,0],moments[row,1])
        A = vec(moments[row,3],moments[row,4])
        momentG, momentA = moments[row,2], moments[row,5]
        if G == vec(real(0)) and A == vec(real(0)) and momentG == real(0) and momentA == real(0):
            return
        pp = wp.max(p[q], real(0))
        sign = real(1) if p[q] >= real(0) or surface[q] == 1 else real(-1)
        eps = real(1.e-5)*wall_packing[0]/supports[q]
        normal = wp.dot(A,G)/wp.max(wp.dot(G,G),eps*eps)
        factor = pp+sign*p[q]-wp.min(wp.min(normal,real(0))+pp,real(0))
        contribution = (factor*G+A)/rho[q]
        relative = vec(velocity[q,0]-linear[body,0],velocity[q,1]-linear[body,1])
        rate[q] += wp.dot(relative,G)-spin[body]*momentG
        out[q,0] -= contribution[0]
        out[q,1] -= contribution[1]
        wp.atomic_add(loads,body,0,mass[q]*contribution[0])
        wp.atomic_add(loads,body,1,mass[q]*contribution[1])
        wp.atomic_add(loads,body,2,mass[q]*(factor*momentG+momentA)/rho[q])

    @wp.kernel(module='unique', enable_backward=False)
    def finish_rhs(rho: wp.array(dtype=real), out: wp.array2d(dtype=real), rate: wp.array(dtype=real),
                   loads: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        i = wp.tid()
        if i < rate.shape[0]:
            if status[0] != 0:
                out[i,0] = real(wp.nan)
                out[i,1] = real(wp.nan)
                rate[i] = real(wp.nan)
            else:
                rate[i] *= real(2)*rho[i]
        if status[0] != 0 and i < loads.shape[0]:
            for j in range(3):
                loads[i,j] = real(0)

    return SimpleNamespace(**locals())
