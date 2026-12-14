"""Check the named scheme against the source DDT1 equation on a resolved mDBC stencil."""
from math import hypot, pi

import pytest
import torch

from warpSPHCore import KernelFunctions, ParticleState, get_torch_precision
from warpSPH.configurations.simulationConfig import SimulationConfig
from warpSPH.modules.deltaSPH import computeDensityDiffusion
from warpSPH.schemes.builder import buildScheme
from warpSPH.utils.domain import buildDomainDescription


@pytest.mark.parametrize('device_name', ['cpu', 'cuda'])
def test_channel_diffusion_with_fluid_wall_and_ghost(runtime, device_name):
    if device_name == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    device, dtype = torch.device(device_name), get_torch_precision()
    # Two staggered fluid densities, one physical wall row and its ghost.
    # Bucket spacing and kernel support come from the Re=10 startup channel.
    points = [(0., .01), (.02, .01), (0., -.01), (.02, -.01)]
    densities = [1., .98, 1.04, .9]
    masses = [.0004, .0004, .0004, .0004]
    H, delta, c0 = .08, .1, 10.
    state = ParticleState(positions=torch.tensor(points, dtype=dtype, device=device),
                          densities=torch.tensor(densities, dtype=dtype, device=device),
                          masses=torch.tensor(masses, dtype=dtype, device=device),
                          supports=torch.full((4,), H, dtype=dtype, device=device),
                          kinds=torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=device))
    bundle = buildScheme('DualSPHysics')
    config = SimulationConfig(device=device, dtype=dtype, dim=2, kernel=KernelFunctions.Wendland2,
                              integrationScheme=bundle.integrationMethod,
                              domain=buildDomainDescription(1., 2, False, device, dtype))
    scheme = bundle.SimulationConfig()
    scheme.fluid.fixedSoundSpeed = c0
    scheme.diffusionParams.densityDelta = delta
    scheme.validate(config)
    actual = computeDensityDiffusion(state, config, scheme, None, None, None)
    # Analytic circular Wendland C2 derivative, W=7/(pi H^2) (1-r/H)^4(1+4r/H).
    reference = [0.] * 4
    for i in (0, 1):
        for j in (0, 1, 2):
            r = hypot(points[i][0]-points[j][0], points[i][1]-points[j][1])
            dot_grad = -140/(pi*H**4) * (1-r/H)**3 * r*r
            reference[i] += delta*H*c0 * (densities[i]/densities[j]-1) * masses[j]*dot_grad / (r*r + (.05*H)**2)
    torch.testing.assert_close(actual, actual.new_tensor(reference), rtol=6e-6 if dtype==torch.float32 else 1e-12, atol=0)
