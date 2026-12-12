"""DualSPHysics mode-1 density diffusion for fixed support and sampled mDBC.

JSphCpu::Interaction_ForcesFluid, DDT_DDT. The shared diffusion traversal
supplies r = x_i - x_j and grad_i W. Its caller multiplies the completed sum
by delta * (support/2) * c0. The factor two below restores DDTkh = delta * support.
"""
from typing import Any

import warp as wp
from warpSPHCore import scalar_t


@wp.func
def ddt1Pair(rho_i: scalar_t, rho_j: scalar_t, mass_j: scalar_t,
             support: scalar_t, r: Any, grad_w: Any):
    rr = wp.dot(r, r)
    # DualSphDef.h ALMOSTZERO, in square metres.
    if rr < scalar_t(1e-18):
        return scalar_t(0)
    eta = scalar_t(0.05) * support
    density_ratio = rho_i / rho_j - scalar_t(1)
    return scalar_t(2) * (density_ratio / (rr + eta * eta)) * wp.dot(r, grad_w) * mass_j
