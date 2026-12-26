"""Device initialization for the released NDSPMHD v2.1 rotor."""
import math

import torch
import warp as wp
from warpSPHCore import get_torch_precision
from warpSPHCore.type_config import scalar_t as Real

from .spmhd import Vec, _allocate, _PI, latticeShape, translatedPosition


_RADIUS = 0.1
_SPEED = 2.
_DENSITY = 10.


@wp.kernel(enable_backward=False)
def _hexagonalGrid(nx: int, dx: Real, dy: Real, xmin: Real, ymin: Real,
                   rmin: Real, rmax: Real, points: wp.array2d(dtype=Real),
                   keep: wp.array(dtype=wp.bool)):
    i = wp.tid()
    x, y = translatedPosition(i, nx, dx, dy, xmin, ymin)
    points[i, 0] = x
    points[i, 1] = y
    r = wp.sqrt(x*x + y*y)
    keep[i] = r >= rmin and r <= rmax


def _clippedGrid(lower, upper, separation, radialCut, periodic, device):
    lx, ly = (b-a for a, b in zip(lower, upper))
    nx, ny = latticeShape(lx, ly, separation, periodic=periodic)
    if min(nx, ny) < 2:
        raise ValueError('Insufficient rotor resolution')
    points = torch.empty((nx*ny, 2), device=device, dtype=get_torch_precision())
    keep = torch.empty(nx*ny, device=device, dtype=torch.bool)
    wp.launch(_hexagonalGrid, dim=len(points), device=str(device), inputs=[
        nx, lx/nx, ly/ny, *lower, *radialCut, wp.from_torch(points), wp.from_torch(keep)])
    # Stable compaction retains the source's x-fastest particle numbering.
    return points[keep]


@wp.kernel(enable_backward=False)
def _rotorPrimitives(m: Real, gamma: Real, hfact: Real, supportFactor: Real,
                     rdisk: Real, speed: Real, diskDensity: Real, bx: Real,
                     points: wp.array2d(dtype=Real), velocity: wp.array(dtype=Vec),
                     field: wp.array(dtype=Vec), density: wp.array(dtype=Real),
                     energy: wp.array(dtype=Real), h: wp.array(dtype=Real),
                     support: wp.array(dtype=Real)):
    i = wp.tid()
    x, y = points[i, 0], points[i, 1]
    rho = Real(1)
    v = Vec(Real(0), Real(0), Real(0))
    if wp.sqrt(x*x+y*y) <= rdisk:
        rho = diskDensity
        v = Vec(-speed*y/rdisk, speed*x/rdisk, Real(0))
    velocity[i] = v
    field[i] = Vec(bx, Real(0), Real(0))
    density[i] = rho
    energy[i] = Real(1)/((gamma-Real(1))*rho)
    hi = hfact*wp.sqrt(m/rho)
    h[i] = hi
    support[i] = supportFactor*hi


def sampleRotor(config, device):
    """Place equal-mass particles in two concentric close-packed regions."""
    c = config
    diskSpacing = c.psep*math.sqrt(1./_DENSITY)
    ambient = _clippedGrid(c.xmin, c.xmax, c.psep, (_RADIUS, math.inf), True, device)
    disk = _clippedGrid((-_RADIUS,)*2, (_RADIUS,)*2, diskSpacing,
                       (0., _RADIUS-.01*diskSpacing), False, device)
    positions = torch.cat((ambient, disk))
    diskArea = _PI*_RADIUS**2
    area = math.prod(b-a for a, b in zip(c.xmin, c.xmax))
    mass = ((area-diskArea) + _DENSITY*diskArea)/len(positions)
    state = _allocate(c, len(positions), device, mass)
    state.positions = positions
    wp.launch(_rotorPrimitives, dim=len(positions), device=str(device), inputs=[
        mass, c.gamma, c.hfact, c.radius, _RADIUS, _SPEED, _DENSITY, 5./math.sqrt(4.*_PI),
        wp.from_torch(positions), wp.from_torch(state.velocities, dtype=Vec), wp.from_torch(state.field, dtype=Vec),
        wp.from_torch(state.densities), wp.from_torch(state.internalEnergies),
        wp.from_torch(state.smoothingLengths), wp.from_torch(state.supports)])
    return state
