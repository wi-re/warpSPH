"""Fluid position images and density in the DualSPHysics symplectic update."""
import torch
import warp as wp
from warpSPHCore import scalar_t
from warpSPHCore.autograd.stream import torchWarpStream

from ...math import getPeriodicPositions


def periodicFluidPositions(state, domain):
    """Use the primary image for fluid. Wall and ghost sites stay in their body chart."""
    positions = state.positions
    return torch.where((state.kinds == 0).unsqueeze(-1), getPeriodicPositions(positions, domain), positions)


@wp.kernel
def _correctDensity(start: wp.array(dtype=scalar_t), midpoint: wp.array(dtype=scalar_t),
                    rate: wp.array(dtype=scalar_t), kinds: wp.array(dtype=wp.int32),
                    timestep: wp.array(dtype=scalar_t), density: wp.array(dtype=scalar_t)):
    i = wp.tid()
    if kinds[i] == 0:
        # rho_new = rho_n (1 + q/2)/(1 - q/2), q = dt R_mid/rho_mid.
        # Write the increment explicitly to retain small compressions at rest.
        q = timestep[0] * rate[i] / midpoint[i]
        density[i] = start[i] + start[i] * q / (scalar_t(1) - scalar_t(0.5) * q)
    else:
        density[i] = midpoint[i]


def correctDensity(start, midpoint, rate, kinds, dt):
    """Accept the midpoint rate of fluid rows and carry the reconstructed wall density."""
    density = torch.empty_like(start)
    timestep = torch.as_tensor(dt, device=start.device, dtype=start.dtype).reshape(1)
    with torchWarpStream(start.device):
        wp.launch(_correctDensity, dim=start.numel(), device=str(start.device),
                  inputs=[wp.from_torch(a) for a in (start, midpoint, rate, kinds, timestep)],
                  outputs=[wp.from_torch(density)])
    return density
