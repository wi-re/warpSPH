"""Periodic SPMHD controls in a unit box, unit density, unit pressure."""
import math

import torch
from warpSPHCore import KernelFunctions, get_torch_precision
from warpSPHCore.util.latticeDensity import latticeDensityFactor
from warpSPHIntegrators.schemes import IntegrationSchemeType

from ..configurations.simulationConfig import buildConfig
from ..configurations.spmhd import SPMHDConfig
from ..modules.spmhd import refreshDensity
from ..systems.spmhd import SPMHDState, SPMHDSystem
from ..utils.domain import buildDomainDescription
from .regular import sampleRegularParticles


def periodicSPMHD(case, nx=64, *, dim=1, model=SPMHDConfig(), device='cpu',
                  kernel=KernelFunctions.CubicSpline, verletScale=1.2):
    """Return a system, simulation config and RK4 driver. All lengths in box units."""
    if nx < 16 or dim not in (1, 2, 3):
        raise ValueError('Use nx >= 16 and one, two or three spatial dimensions')
    if not math.isfinite(verletScale) or verletScale < 1.:
        raise ValueError('verletScale must be finite and at least 1')
    device = torch.device(device)
    dtype = get_torch_precision()
    domain = buildDomainDescription(1., dim, True, device, dtype)
    config, driver = buildConfig(
        nx=nx, dx=1 / nx, n_h=4., dim=dim, domain=domain, device=device, dtype=dtype,
        kernel=kernel, calibrateNormalization=False,
        integrationScheme=IntegrationSchemeType.rungeKutta4, cflFactor=0.25, verletScale=verletScale)
    particles = sampleRegularParticles(nx, domain, config.targetNeighbors, dx=config.dx)
    x = particles.positions
    n = len(x)
    b = x.new_zeros((n, 3))
    v = torch.zeros_like(b)
    if case == 'alfven':
        phase = 2 * math.pi * x[:, 0]
        b[:, 0] = 1.
        b[:, 1] = 0.1 * phase.cos()
        b[:, 2] = 0.1 * phase.sin()
        v[:, 1:] = -b[:, 1:] / math.sqrt(model.mu)
    elif case == 'divergence':
        b[:, 0] = 0.01 * (4 * math.pi * x[:, 0]).sin()
    elif case in ('sound', 'guide'):
        v[:, 0] = 0.001 * (8 * math.pi * x[:, 0]).sin()
        if case == 'guide':
            b[:, 0] = 4.
    elif case == 'uniform':
        b[:] = x.new_tensor([0.5, 0.25, -0.125])
        v[:] = x.new_tensor([0.25, -0.125, 0.5])
    else:
        raise ValueError(f'Unknown periodic SPMHD control {case!r}')
    factor = latticeDensityFactor(config.kernel, config.n_h, dim)
    ids = torch.arange(n, device=device, dtype=torch.int32)
    state = SPMHDState(
        positions=x, velocities=v, supports=particles.supports, masses=particles.masses * factor,
        densities=particles.densities, internalEnergies=x.new_full((n,), 1 / (model.gamma - 1)),
        fieldOverDensity=b, cleaning=x.new_zeros(n), kinds=torch.zeros_like(ids),
        materials=torch.zeros_like(ids), UIDs=ids, UIDcounter=n)
    system = SPMHDSystem(state=state, domain=domain)
    refreshDensity(system, config, volumeDensity=model.volumeDensity, volumeExponent=model.volumeExponent)
    torch.testing.assert_close(state.densities, torch.ones_like(state.densities))
    state.fieldOverDensity = b / state.densities[:, None]
    return system, config, driver
