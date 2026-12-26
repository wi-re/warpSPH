"""Device initialization for the Tricco and Price (2012) planar blast."""

import warp as wp
from warpSPHCore.type_config import scalar_t as Real

from .spmhd import Vec, _allocate, latticeShape, translatedPosition

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.kernel
def _blast(nx: int, dx: Real, dy: Real, xmin: Real, ymin: Real,
           positions: wp.array2d(dtype=Real), velocity: wp.array(dtype=Vec),
           field: wp.array(dtype=Vec), energy: wp.array(dtype=Real)):
    i = wp.tid()
    x, y = translatedPosition(i, nx, dx, dy, xmin, ymin)
    positions[i, 0] = x
    positions[i, 1] = y
    velocity[i] = Vec()
    field[i] = Vec(Real(10.), Real(0.), Real(0.))
    radius = Real(.125)
    if x*x + y*y < radius*radius:
        # _allocate has already set the ambient specific energy at unit density.
        energy[i] *= Real(100.)


def sampleBlast(config, device):
    """Sample a uniform periodic lattice with a central thermal overpressure."""
    lx, ly = (hi-lo for lo, hi in zip(config.xmin, config.xmax, strict=True))
    nx, ny = latticeShape(lx, ly, config.psep)
    if min(nx, ny) < 2:
        raise ValueError('Insufficient periodic resolution for the magnetized blast')
    count = nx*ny
    state = _allocate(config, count, device, lx*ly/count)
    wp.launch(_blast, dim=count, device=str(device), inputs=[
        nx, lx/nx, ly/ny, *config.xmin, wp.from_torch(state.positions),
        wp.from_torch(state.velocities, dtype=Vec), wp.from_torch(state.field, dtype=Vec),
        wp.from_torch(state.internalEnergies)])
    return state
