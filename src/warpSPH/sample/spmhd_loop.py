"""Device-side initial conditions for the NDSPMHD v2.1 current loop."""

import warp as wp
from warpSPHCore.type_config import scalar_t as Real

from .spmhd import Vec, _allocate, latticeShape, translatedPosition

wp.set_module_options({'fuse_fp': False})


@wp.kernel(enable_backward=False)
def _loop(
    nx: int, dx: Real, dy: Real, xmin: Real, ymin: Real, positions: wp.array2d(dtype=Real),
    velocities: wp.array(dtype=Vec), field: wp.array(dtype=Vec),
):
    i = wp.tid()
    x, y = translatedPosition(i, nx, dx, dy, xmin, ymin)
    positions[i, 0] = x
    positions[i, 1] = y
    velocities[i] = Vec(Real(2.), Real(1.), Real(0.))
    radius = wp.sqrt(x*x + y*y)
    field[i] = Vec()
    if radius < Real(.3):
        amplitude = Real(1.e-3)
        field[i] = Vec(amplitude * (-y / radius), amplitude * (x / radius), Real(0.))


def sampleLoop(config, device):
    """Sample direct B, uniform gas and a close-packed Cartesian lattice."""
    lx, ly = (upper-lower for lower, upper in zip(config.xmin, config.xmax, strict=True))
    nx, ny = latticeShape(lx, ly, config.psep)
    if min(nx, ny) < 2:
        raise ValueError('Insufficient periodic resolution for the current loop')
    count = nx * ny
    state = _allocate(config, count, device, lx*ly/count)
    wp.launch(_loop, dim=count, device=str(device), inputs=[
        nx, lx/nx, ly/ny, *config.xmin, wp.from_torch(state.positions),
        wp.from_torch(state.velocities, dtype=Vec), wp.from_torch(state.field, dtype=Vec),
    ])
    return state
