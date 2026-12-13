"""DualSPHysics Fourtakas density-diffusion pair, JSphCpu::Interaction_ForcesFluid.

Modes 2 and 3 share this fluid pair. The shared density traversal implements
their distinct wall rules. H is the compact support radius and r = x_i - x_j.
The caller multiplies the sum by delta * H/2 * c0.
"""
from typing import Any

import warp as wp
from warpSPHCore import scalar_t


@wp.func
def ddt2Pair(rho_i: scalar_t, rho_j: scalar_t, volume_j: scalar_t,
             support: scalar_t, r: Any, grad_w: Any, dz: scalar_t,
             rho0: scalar_t, gamma: scalar_t, gravity_scale_z: scalar_t):
    # |gravity_scale_z| = rho0 * |g_z| / B, where B = rho0 * c0^2 / gamma.
    hydro_ratio = scalar_t(1) + wp.abs(gravity_scale_z) * dz
    drho = rho0 * (wp.pow(hydro_ratio, scalar_t(1) / gamma) - scalar_t(1))
    eta = scalar_t(0.05) * support
    return (-scalar_t(2) * volume_j * (rho_j - rho_i - drho)
            * wp.dot(r, grad_w) / (wp.dot(r, r) + eta * eta))
