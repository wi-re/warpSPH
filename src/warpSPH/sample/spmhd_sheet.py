"""Device initialization for the Gardiner and Stone (2005) current sheet."""

import warp as wp
from warpSPHCore.type_config import scalar_t as Real

from .spmhd import Vec, _PI, _uniformPlane, translatedPosition

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.kernel
def _sheet(nx: int, dx: Real, dy: Real, xmin: Real, ymin: Real, pi: Real, amplitude: Real,
           positions: wp.array2d(dtype=Real), velocity: wp.array(dtype=Vec), field: wp.array(dtype=Vec)):
    i = wp.tid()
    x, y = translatedPosition(i, nx, dx, dy, xmin, ymin)
    by = Real(-1.) if Real(.5) <= x and x <= Real(1.5) else Real(1.)
    zero = Real(0.)
    positions[i, 0] = x
    positions[i, 1] = y
    velocity[i] = Vec(amplitude*wp.sin(pi*y), zero, zero)
    field[i] = Vec(zero, by, zero)


def sampleSheet(config, device):
    """Sample the two tangential field jumps on the released periodic lattice."""
    state, lattice = _uniformPlane(config, device, pressure=.1)
    wp.launch(_sheet, dim=state.UIDcounter, device=str(device), inputs=[
        *lattice, *config.xmin, _PI, .1, wp.from_torch(state.positions),
        wp.from_torch(state.velocities, dtype=Vec), wp.from_torch(state.field, dtype=Vec)])
    return state
