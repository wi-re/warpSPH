"""Native hexagonal left and right lattices of the v2.1 2D Brio–Wu deck."""
import math

import torch
import warp as wp
from warpSPHCore.type_config import scalar_t as Real

from .spmhd import Vec, _allocate, latticeShape, translatedPosition

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.kernel
def _lattice(start: int, columns: int, xmin: Real, dx: Real, dy: Real,
             density: Real, thermal: Real, transverseField: Real, h: Real,
             radius: Real, fixedInner: Real, left: bool,
             positions: wp.array2d(dtype=Real), velocities: wp.array(dtype=Vec),
             field: wp.array(dtype=Vec), densities: wp.array(dtype=Real),
             energies: wp.array(dtype=Real), lengths: wp.array(dtype=Real),
             supports: wp.array(dtype=Real), kinds: wp.array(dtype=wp.int32)):
    local = wp.tid()
    i = start + local
    x, y = translatedPosition(local, columns, dx, dy, xmin, Real(0.))
    positions[i, 0] = x
    positions[i, 1] = y
    velocities[i] = Vec()
    field[i] = Vec(Real(.75), transverseField, Real(0.))
    densities[i] = density
    energies[i] = thermal
    lengths[i] = h
    supports[i] = radius*h
    if (left and x < fixedInner) or (not left and x > fixedInner):
        kinds[i] = 1


def sampleSPMHDBrio2D(config, device):
    """Sample both halves on CUDA and assign the reference's fixed parents."""
    c = config
    lo, hi = c.xmin[0], c.xmax[0]
    height = c.xmax[1] - c.xmin[1]
    leftSpacing, rightSpacing = c.psep, c.psep*math.sqrt(8.)
    nx, ny = latticeShape(-lo, height, leftSpacing)
    rx, ry = latticeShape(hi, height, rightSpacing)
    nLeft, nRight = nx*ny, rx*ry
    mass = (-lo*height)/nLeft
    state = _allocate(c, nLeft + nRight, device, mass)
    arrays = (wp.from_torch(state.positions), wp.from_torch(state.velocities, dtype=Vec),
              wp.from_torch(state.field, dtype=Vec), wp.from_torch(state.densities),
              wp.from_torch(state.internalEnergies), wp.from_torch(state.smoothingLengths),
              wp.from_torch(state.supports), wp.from_torch(state.kinds))
    for start, columns, rows, xmin, width, density, pressure, by, fixedX in (
            (0, nx, ny, lo, -lo, 1., 1., 1., lo + 1.1*c.radius*c.hfact*leftSpacing),
            (nLeft, rx, ry, 0., hi, .125, .1, -1., hi - 1.1*c.radius*c.hfact*rightSpacing)):
        thermal = pressure / ((c.gamma-1.)*density)
        h = c.hfact*math.sqrt(mass/density)
        wp.launch(_lattice, columns*rows, device=str(device),
                  inputs=[start, columns, xmin, width/columns, height/rows, density,
                          thermal, by, h, c.radius, fixedX, start == 0, *arrays])

    # set_fixedbound uses raw coordinates and the first mobile particle in
    # particle order on ties. This setup-only operation does not enter replay.
    fixed = torch.nonzero(state.kinds, as_tuple=True)[0]
    delta = state.positions[fixed, None, :] - state.positions[None, :, :]
    distance2 = delta.square().sum(dim=-1)
    distance2.masked_fill_(state.kinds[None, :] != 0, torch.inf)
    state.fixedParent[fixed] = distance2.argmin(dim=1).to(state.fixedParent.dtype)
    return state
