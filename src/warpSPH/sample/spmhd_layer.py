"""Primitive particle setup for the planar shear and total-pressure-balanced layers."""

import math

import warp as wp
from warpSPHCore.type_config import scalar_t as Real

from .spmhd import Vec, _allocate, _PI, latticeShape, translatedPosition

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.kernel
def _layer(outerCount: int, outerColumns: int, innerColumns: int,
           outerDx: Real, outerDy: Real, innerDx: Real, innerDy: Real,
           mass: Real, gamma: Real, hfact: Real, radius: Real, tau: Real,
           exteriorBx: Real, contact: bool, unseeded: bool,
           positions: wp.array2d(dtype=Real), velocity: wp.array(dtype=Vec),
           field: wp.array(dtype=Vec), density: wp.array(dtype=Real),
           energy: wp.array(dtype=Real), h: wp.array(dtype=Real), support: wp.array(dtype=Real)):
    i = wp.tid()
    zero = Real(0.)
    quarter = Real(.25)
    half = Real(.5)
    x, y = zero, zero
    rho = Real(1.)
    vx = half
    bx = exteriorBx
    pressure = Real(2.5)

    # The release lays down the lower, upper, and middle regions in this order.
    if i < outerCount:
        x, y = translatedPosition(i, outerColumns, outerDx, outerDy, -half, -half)
    elif i < 2*outerCount:
        x, y = translatedPosition(i-outerCount, outerColumns, outerDx, outerDy, -half, quarter)
    else:
        x, y = translatedPosition(i-2*outerCount, innerColumns, innerDx, innerDy, -half, -quarter)
        rho = Real(2.)
        vx = -half
        if contact:
            bx = Real(1.5)
            pressure = Real(1.5)

    vy = zero
    if contact:
        vx = zero
    elif not unseeded:
        strip = Real(1.)/Real(40.)
        if wp.abs(y-quarter) < strip:
            vy = strip*wp.sin(-tau*(x+half)*Real(6.))
        elif wp.abs(y+quarter) < strip:
            vy = strip*wp.sin(tau*(x+half)*Real(6.))

    positions[i, 0] = x
    positions[i, 1] = y
    velocity[i] = Vec(vx, vy, zero)
    field[i] = Vec(bx, zero, zero)
    density[i] = rho
    energy[i] = pressure/((gamma-Real(1.))*rho)
    hi = hfact*wp.sqrt(mass/rho)
    h[i] = hi
    support[i] = radius*hi


def sampleLayer(config, device):
    """Reproduce the release hexagonal fills and mass before the startup sums."""
    c = config
    # Setup declares periodicity after filling all three regions, so each
    # region retains the raw integer row count.
    nx, ny = latticeShape(1., .25, c.psep, periodic=False)
    nxMid, nyMid = latticeShape(1., .5, c.psep*math.sqrt(.5), periodic=False)
    if min(nx, ny, nxMid, nyMid) < 2:
        raise ValueError('Insufficient planar layer resolution')
    nOuter = nx*ny
    n = 2*nOuter + nxMid*nyMid
    mass = .25/nOuter
    state = _allocate(c, n, device, mass)
    wp.launch(_layer, dim=n, device=str(device), inputs=[
        nOuter, nx, nxMid, 1./nx, .25/ny, 1./nxMid, .5/nyMid,
        mass, c.gamma, c.hfact, c.radius, 2.*_PI, c.layerBx, c.contact, c.unseeded,
        wp.from_torch(state.positions), wp.from_torch(state.velocities, dtype=Vec),
        wp.from_torch(state.field, dtype=Vec), wp.from_torch(state.densities),
        wp.from_torch(state.internalEnergies), wp.from_torch(state.smoothingLengths),
        wp.from_torch(state.supports)])
    return state
