"""Unfloored scalar ideal-gas closure for Warp physics kernels."""
import warp as wp
from warpSPHCore import scalar_t


@wp.func
def idealGasPressure(rho: scalar_t, u: scalar_t, gamma: scalar_t):
    return (gamma - scalar_t(1.)) * rho * u


@wp.func
def idealGasSoundSpeed(rho: scalar_t, pressure: scalar_t, gamma: scalar_t):
    return wp.sqrt(gamma * pressure / rho)
