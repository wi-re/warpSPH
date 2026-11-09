"""Warp meshless diagnostic refresh with its original arithmetic options."""
import warp as wp
from warpSPHCore import scalar_t

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

@wp.kernel
def _diagnostics(volume: wp.array(dtype=scalar_t), rho: wp.array(dtype=scalar_t), pressure: wp.array(dtype=scalar_t),
                 gamma: wp.array(dtype=scalar_t), nngb: scalar_t, ball: scalar_t, exponent: scalar_t,
                 support: wp.array(dtype=scalar_t), sound: wp.array(dtype=scalar_t), entropy: wp.array(dtype=scalar_t)):
    i = wp.tid()
    v = nngb * volume[i] / ball
    h = wp.pow(v, exponent)
    if exponent == scalar_t(.5):
        h = wp.sqrt(v)
    if exponent == scalar_t(1.):
        h = v
    support[i] = h
    density = wp.max(rho[i], scalar_t(1.e-30))
    sound[i] = wp.sqrt(gamma[i] * pressure[i] / density)
    entropy[i] = pressure[i] / wp.pow(density, gamma[i])

