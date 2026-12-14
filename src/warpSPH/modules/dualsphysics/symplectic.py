"""Fluid density in JSphCpu::ComputeSymplecticCorr, before shifting and contact."""
import torch
import warp as wp
from warpSPHCore import scalar_t
from warpSPHCore.autograd.stream import torchWarpStream


@wp.kernel
def _correctDensity(start: wp.array(dtype=scalar_t), midpoint: wp.array(dtype=scalar_t),
                    rate: wp.array(dtype=scalar_t), kinds: wp.array(dtype=wp.int32),
                    timestep: wp.array(dtype=scalar_t), wallStart: wp.array(dtype=scalar_t),
                    integrateWalls: bool, rho0: scalar_t, density: wp.array(dtype=scalar_t)):
    i = wp.tid()
    wall = integrateWalls and kinds[i] == 1
    if kinds[i] == 0 or wall:
        # rho_new = rho_n (1 + q/2)/(1 - q/2), q = dt R_mid/rho_mid.
        # Write the increment explicitly to retain small compressions at rest.
        q = timestep[0] * rate[i] / midpoint[i]
        anchor = wallStart[i] if wall else start[i]
        accepted = anchor + anchor * q / (scalar_t(1) - scalar_t(0.5) * q)
        density[i] = wp.max(rho0, accepted) if wall else accepted
    else:
        density[i] = midpoint[i]


def correctDensity(start, midpoint, rate, kinds, dt, *, wallStart=None, rho0=0.0):
    """Padé-correct fluid and optionally DBC/original-mDBC rows about their predictor anchor."""
    density = torch.empty_like(start)
    timestep = torch.as_tensor(dt, device=start.device, dtype=start.dtype).reshape(1)
    with torchWarpStream(start.device):
        wp.launch(_correctDensity, dim=start.numel(), device=str(start.device),
                  inputs=[wp.from_torch(a) for a in (start, midpoint, rate, kinds, timestep,
                                                       start if wallStart is None else wallStart)]
                         + [wallStart is not None, rho0],
                  outputs=[wp.from_torch(density)])
    return density
