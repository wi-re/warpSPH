"""Warp conserved-to-primitive reference with its original arithmetic flags."""
import warp as wp
from warpSPHCore.type_config import scalar_t
from ._warp_ideal_gas import idealGasPressure
wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

@wp.kernel
def _primitives(Q: wp.array2d(dtype=scalar_t), volume: wp.array(dtype=scalar_t), gamma: scalar_t,
                rho: wp.array(dtype=scalar_t), vel: wp.array2d(dtype=scalar_t), pressure: wp.array(dtype=scalar_t),
                energy: wp.array(dtype=scalar_t)):
    i = wp.tid()
    m = Q[i, 0]
    density = m / volume[i]
    speed2 = scalar_t(0.)
    for c in range(vel.shape[1]):
        v = Q[i, c + 1] / m
        vel[i, c] = v
        speed2 += v * v
    kinetic = scalar_t(.5) * speed2
    rho[i] = density
    pressure[i] = wp.max(idealGasPressure(density, Q[i, Q.shape[1] - 1] / m - kinetic, gamma), scalar_t(1.e-30))
    energy[i] = Q[i, Q.shape[1] - 1] / wp.max(m, scalar_t(1.e-30)) - kinetic

