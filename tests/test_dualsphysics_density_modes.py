"""Stock DDT modes on the named scheme's public density-diffusion stage."""
from math import pi

import pytest
import torch

from warpSPHCore import (KernelFunctions, ParticleState, SupportScheme, buildVerletList,
                         get_torch_precision, setNeighborLanes)
from warpSPHCore._backend import BACKEND
from warpSPHCore.enumTypes import OperationDirection
from warpSPH.configurations.simulationConfig import SimulationConfig
from warpSPH.enumTypes import DualDensityModes
from warpSPH.modules.deltaSPH import computeDensityDiffusion, computeScalarFieldDiffusion
from warpSPH.native import backend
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
@pytest.mark.parametrize('mode,original_dbc,wall_blocked', [
    pytest.param(1, False, False, id='ddt1'),
    pytest.param(1, True, True, id='ddt1-dbc'),
    pytest.param(2, False, True, id='ddt2'),
    pytest.param(3, False, False, id='ddt2full'),
])
def test_density_mode_derivatives(runtime, device_name, lanes, mode, original_dbc, wall_blocked):
    if BACKEND != 'warp' or backend() != 'warp':
        pytest.skip('DualSPHysics density diffusion requires Warp')
    if device_name == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype, device = get_torch_precision(), torch.device(device_name)

    def values(v):
        return torch.tensor(v, dtype=dtype, device=device)

    bundle = buildScheme('DualSPHysics')
    domain = buildDomainDescription(2., 2, False, device, dtype)
    config = SimulationConfig(device=device, dtype=dtype, dim=2, kernel=KernelFunctions.Wendland2,
                              integrationScheme=bundle.integrationMethod, domain=domain)
    kinds = torch.tensor([0, 0, 0, 0, 1, 2], dtype=torch.int32, device=device)
    writes = torch.tensor([3, 3, 3, 0, 3, 3], dtype=torch.int32, device=device)

    def particles(positions, supports, masses, densities):
        return ParticleState(positions=positions, supports=supports, masses=masses,
                             densities=densities, kinds=kinds)

    inputs = (
        values([[-.005, .004], [.027, .014], [.055, -.009], [.081, .008], [-.043, .007], [.003, -.016]]),
        values([.066, .061, .073, .064, .064, .067]),
        values([.020, .025, .028, .022, .024, .023]),
        values([998., 1005., 992., 1001., 1014., 953.]),
    )
    directions = (
        values([[.017, -.006], [-.013, .008], [.019, .011], [-.011, -.017], [.008, .012], [-.010, -.013]]),
        values([.024, -.031, .015, .027, -.018, .019]),
        values([.012, -.006, .017, -.009, .004, -.003]),
        values([-18., 29., -13., 17., 8., -21.]),
    )
    gravity = values([3., -8.])
    seed = values([1., -1.5, .65, .8, -.7, 1.2])
    # The physical wall lies within the first fluid row's support only. The
    # fourth fluid row has both writes disabled. Freeze topology for the VJP.
    adjacency = buildVerletList(particles(*inputs), domain, 1., SupportScheme.SuperSymmetric)

    def diffusion(fields):
        return computeScalarFieldDiffusion(
            particles(*fields), config, adjacency, DualDensityModes[mode],
            operationMode=OperationDirection.AllToFluid, rho0=1000., c0=20., gamma=4.,
            gravity=gravity, originalDBC=original_dbc, sweepWrites=writes,
        )

    setNeighborLanes(lanes)
    try:
        leaves = tuple(field.detach().requires_grad_() for field in inputs)
        rate = diffusion(leaves)
        assert bool(rate[0] == 0) == wall_blocked
        torch.testing.assert_close(rate[3:], torch.zeros_like(rate[3:]), rtol=0., atol=0.)
        masked_seed = seed.clone()
        first_active = 1 if wall_blocked else 0
        masked_seed[first_active:3] = 0.
        for gradient in torch.autograd.grad(rate, leaves, masked_seed, retain_graph=True):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0., atol=0.)
        gradients = torch.autograd.grad(rate, leaves, seed)
        # Resolving the small hydrostatic density difference needs a larger FP32 step.
        eps, rtol = (1.2e-2, 2e-3) if dtype == torch.float32 else (1e-6, 2e-7)
        differences = []
        with torch.no_grad():
            for index, direction in enumerate(directions):
                plus, minus = list(inputs), list(inputs)
                plus[index] = plus[index] + eps * direction
                minus[index] = minus[index] - eps * direction
                differences.append(((diffusion(plus) - diffusion(minus)) @ seed) / (2 * eps))
        expected = torch.stack(differences)
        assert torch.all(expected.abs() > .1), expected
        actual = torch.stack([(gradient * direction).sum() for gradient, direction in zip(gradients, directions)])
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=0.,
                                   msg=lambda msg: 'Input order: positions, supports, masses, densities\n' + msg)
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
