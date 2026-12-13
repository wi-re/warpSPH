"""Stock DDT modes on the named scheme's public density-diffusion stage."""
from math import pi

import pytest
import torch

from warpSPHCore import (KernelFunctions, ParticleState, SupportScheme, buildVerletList,
                         get_torch_precision, setNeighborLanes)
from warpSPH.configurations.simulationConfig import SimulationConfig
from warpSPH.enumTypes import DualDensityModes
from warpSPH.modules.deltaSPH import computeDensityDiffusion
from warpSPH.schemes.builder import buildScheme
from warpSPH.utils.domain import buildDomainDescription


@pytest.mark.parametrize('device_name,lanes', [('cpu', 1), ('cuda', 1), ('cuda', 32)])
@pytest.mark.parametrize('csr', [False, True])
def test_density_modes_at_sampled_wall(runtime, device_name, lanes, csr):
    if device_name == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype = get_torch_precision()
    device = torch.device(device_name)
    def values(v):
        return torch.tensor(v, dtype=dtype, device=device)

    bundle = buildScheme('DualSPHysics')
    sc = bundle.SimulationConfig()
    h, mass, delta, c0 = .0625, .025, .1, 20.
    domain = buildDomainDescription(2., 2, False, device, dtype)
    cfg = SimulationConfig(device=device, dtype=dtype, dim=2, kernel=KernelFunctions.Wendland2,
                           integrationScheme=bundle.integrationMethod, domain=domain)
    sc.fluid.fixedSoundSpeed = values(c0)
    sc.fluid.restDensity = 1000.
    sc.fluid.polytropicExponent = 4.
    sc.diffusionParams.densityDelta = delta
    sc.gravityConfig.active = True
    sc.gravityConfig.direction = [.6, -.8]
    sc.gravityConfig.magnitude = 10.
    positions = values([[0., 0.], [.01, .005], [h, 0.], [0., .008]])
    state = ParticleState(positions=positions, supports=values([h]*4), masses=values([mass]*4),
                          densities=values([1000., 1005., 990., 950.]),
                          kinds=torch.tensor([0,0,1,2], dtype=torch.int32, device=device))
    # JSphCpu.cpp, InteractionForcesFluid. One fluid neighbour, one physical wall
    # at exactly H (zero kernel gradient), one ghost. Core uses compact support H.
    x, z = (float(v) for v in positions[1].tolist())
    r2 = x*x + z*z
    dot_w = -140. / (pi*h**4) * (1.-r2**.5/h)**3 * r2
    weight = delta*h*c0*mass*dot_w / (r2 + (.05*h)**2)
    drho = 1000.*((1. - 4.*8.*z/c0**2)**.25 - 1.)
    expected1 = weight*(1000./1005.-1.)
    expected3 = -weight*(1005.-1000.-drho)/1005.
    setNeighborLanes(lanes)
    try:
        adj = buildVerletList(state, domain, 1., SupportScheme.SuperSymmetric) if csr else None
        for mode, walls, answer in [(0, 'english2025', 0.), (1, 'dualsphysicsOriginal', expected1),
                                    (1, 'dualsphysicsDBC', 0.), (2, 'english2025', 0.),
                                    (3, 'english2025', expected3)]:
            sc.mdbcDensityScheme = walls
            sc.diffusionParams.densityDiffusionTerm = DualDensityModes[mode]
            sc.validate(cfg)
            actual = computeDensityDiffusion(state, cfg, sc, adj, None, None)
            tol = 3e-5 if dtype == torch.float32 else 2e-12
            torch.testing.assert_close(actual[0], values(answer), rtol=tol, atol=0.)
            torch.testing.assert_close(actual[2:], values([0.,0.]), rtol=0., atol=0.)
    finally:
        setNeighborLanes(None)


@pytest.mark.parametrize('device_name,lanes', [('cpu', 1), ('cuda', 1), ('cuda', 32)])
def test_cpu_wall_write_uses_separating_velocity(runtime, device_name, lanes):
    """A wall at H has zero force and continuity. Positive ViscDt alone writes its DDT sentinel."""
    from warpSPH.modules.dualsphysics.interactions import cpuInteractionRates
    if device_name == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype, device = get_torch_precision(), torch.device(device_name)
    def values(x):
        return torch.tensor(x, device=device, dtype=dtype)

    bundle = buildScheme('DualSPHysics')
    sc = bundle.SimulationConfig()
    h, mass, delta, c0 = .0625, .025, .1, 20.
    domain = buildDomainDescription(2., 2, False, device, dtype)
    cfg = SimulationConfig(device=device, dtype=dtype, dim=2, kernel=KernelFunctions.Wendland2,
                           integrationScheme=bundle.integrationMethod, domain=domain)
    sc.mdbcDensityScheme = 'dualsphysicsDBC'
    sc.fluid.fixedSoundSpeed = values(c0)
    sc.diffusionParams.densityDelta = delta
    sc.diffusionParams.densityDiffusionTerm = DualDensityModes[1]
    sc.validate(cfg)
    positions = values([[0.,0.], [.01,.005], [h,0.]])
    state = ParticleState(positions=positions, supports=values([h]*3), masses=values([mass]*3),
                          densities=values([1000.,1005.,1000.]),
                          kinds=torch.tensor([0,0,1], dtype=torch.int32, device=device))
    state.pressures = values([0.,1000.,0.])
    state.velocities = torch.zeros_like(positions)
    state.surfaceIndicators = torch.zeros(3, dtype=torch.int32, device=device)
    x, z = (float(v) for v in positions[1].tolist())
    r2 = x*x + z*z
    dot_w = -140./(pi*h**4) * (1.-r2**.5/h)**3 * r2
    fluid_ddt = delta*h*c0*mass*(1000./1005.-1.)*dot_w/(r2 + (.05*h)**2)
    setNeighborLanes(lanes)
    try:
        csr = buildVerletList(state, domain, 1.25, SupportScheme.SuperSymmetric)
        for adjacency in (None, csr):
            for wall_velocity, answer in [(0., fluid_ddt), (1., 0.), (-1., fluid_ddt)]:
                state.velocities[2,0] = wall_velocity
                density, pressure, viscosity, ddt = cpuInteractionRates(state, cfg, sc, adjacency)
                torch.testing.assert_close(ddt[0], values(answer), rtol=3e-5 if dtype==torch.float32 else 2e-12, atol=0.)
                assert density[0] == 0 and viscosity[0].abs().max() == 0 and pressure[0].abs().max() > 0
    finally:
        setNeighborLanes(None)
