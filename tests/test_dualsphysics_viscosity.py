"""Check the stock viscosity coefficients on oblique relative motion and unequal densities."""
import math
from types import SimpleNamespace

import pytest
import torch

from warpSPH.configurations import DualSPHysicsConfig
from warpSPH.modules.deltaSPH import computeVelocityDiffusion
from warpSPHCore import DomainDescription, KernelFunctions, ParticleState, buildVerletList
from warpSPHCore.type_config import get_torch_precision


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('wall', [False, True], ids=['fluid', 'wall'])
@pytest.mark.parametrize('approaching', [True, False], ids=['approach', 'separate'])
@pytest.mark.parametrize('artificial', [True, False], ids=['artificial', 'laminar'])
def test_viscous_acceleration(runtime, device, wall, approaching, artificial):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype = get_torch_precision()
    positions = torch.tensor([[0., 0.], [.17, 0.]], dtype=dtype, device=device)
    support = .50
    state = ParticleState(
        positions=positions, supports=positions.new_full((2,), support),
        masses=positions.new_tensor([20., 11.]), densities=positions.new_tensor([1050., 880.]),
        kinds=torch.tensor([0, int(wall)], dtype=torch.int32, device=device))
    state.velocities = positions.new_tensor([[.2, .8], [-.4, -.1]]) * (1 if approaching else -1)
    domain = DomainDescription(positions.new_full((2,), -1.), positions.new_ones(2),
                               torch.zeros(2, dtype=torch.bool, device=device), 2)
    config = SimpleNamespace(domain=domain, kernel=KernelFunctions.Wendland2)
    scheme = DualSPHysicsConfig()
    scheme.viscoBoundFactor = .4
    scheme.fluid.fixedSoundSpeed = 20.
    scheme.fluid.restDensity = 1000.
    scheme.diffusionParams.inviscid = artificial
    scheme.diffusionParams.inviscidAlpha = .13
    scheme.diffusionParams.viscidNu = .023
    acceleration = computeVelocityDiffusion(state, config, scheme, buildVerletList(state, domain))

    # JSphCpu::Interaction_ForcesFluid, evaluated with the analytical Core
    # Wendland gradient. This checks viscosity independently of the small
    # difference between Core's normalization and stock's tabulated constants.
    r = positions[0] - positions[1]
    v = state.velocities[0] - state.velocities[1]
    grad = (-140 / (math.pi * support**4)) * (1 - .17 / support)**3 * r
    denominator = .17**2 + .01 * (support / 2)**2
    if artificial:
        compression = min(v.dot(r).item(), 0.)
        pair = .13 * 20 * (support/2) * compression * grad / (965 * denominator)
    else:
        pair = 4 * .023 * r.dot(grad) * v / (1930 * denominator)
    expected = 11 * pair * (.4 if wall else 1.)
    torch.testing.assert_close(acceleration[0], expected, rtol=2e-5, atol=1e-10)
    if not wall:
        torch.testing.assert_close(acceleration[1], -20 * pair, rtol=2e-5, atol=1e-10)
