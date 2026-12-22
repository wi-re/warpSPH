"""Fixed-support Brio–Wu data on a line with two periodic transitions."""
import math

import torch
from warpSPHCore import KernelFunctions, get_torch_precision
from warpSPHCore.util.latticeDensity import latticeDensityFactor
from warpSPHIntegrators.schemes import IntegrationSchemeType

from ..configurations.simulationConfig import buildConfig
from ..modules.spmhd import refreshDensity
from ..systems.spmhd import SPMHDState, SPMHDSystem
from ..utils.domain import buildDomainDescription
from .regular import sampleRegularParticles


BRIO_WU_KERNELS = {'cubic': KernelFunctions.CubicSpline, 'wendland2': KernelFunctions.Wendland2}
DEFAULT_SUPPORT_DX = 4.


def brioWuSPMHD(nx, *, model, kernel=KernelFunctions.CubicSpline, supportDx=DEFAULT_SUPPORT_DX, device='cpu'):
    """Use nx particles per unit length. The central L-to-R jump is at x=0."""
    if kernel not in BRIO_WU_KERNELS.values():
        raise ValueError('Brio–Wu supports the cubic spline and Wendland C2 kernels')
    if nx < 64:
        raise ValueError('Use at least 64 particles per unit length')
    if not math.isfinite(supportDx) or not 0 < supportDx < nx / 2:
        raise ValueError('supportDx must be positive and smaller than half a plateau width in dx')
    if model.gamma != 2 or model.mu != 1:
        raise ValueError('Standard Brio–Wu data require gamma=2 and mu=1')
    device = torch.device(device)
    dtype = get_torch_precision()
    domain = buildDomainDescription(2., 1, True, device, dtype)
    config, driver = buildConfig(
        nx=2 * nx, dx=1 / nx, n_h=supportDx, dim=1, domain=domain, device=device, dtype=dtype,
        kernel=kernel, calibrateNormalization=False,
        integrationScheme=IntegrationSchemeType.rungeKutta4, cflFactor=0.25, verletScale=1.2)
    particles = sampleRegularParticles(2 * nx, domain, config.targetNeighbors, dx=config.dx)
    x = particles.positions
    left = x[:, 0] < 0
    density = torch.where(left, x.new_tensor(1.), x.new_tensor(0.125))
    pressure = torch.where(left, x.new_tensor(1.), x.new_tensor(0.1))
    b = x.new_zeros((len(x), 3))
    b[:, 0] = 0.75
    b[:, 1] = torch.where(left, 1., -1.)

    factor = latticeDensityFactor(config.kernel, config.n_h, 1)
    ids = torch.arange(len(x), device=device, dtype=torch.int32)
    state = SPMHDState(
        positions=x, velocities=torch.zeros_like(b), supports=particles.supports,
        masses=particles.masses * factor * density, densities=density,
        internalEnergies=pressure / ((model.gamma - 1) * density),
        fieldOverDensity=b / density[:, None], cleaning=x.new_zeros(len(x)),
        kinds=torch.zeros_like(ids), materials=torch.zeros_like(ids), UIDs=ids, UIDcounter=len(x))
    system = SPMHDSystem(state=state, domain=domain)
    refreshDensity(system, config)
    # Density varies within a support radius of each jump. Set the prescribed
    # pressure and B using the measured startup sum, with no density clipping.
    state.internalEnergies = pressure / ((model.gamma - 1) * state.densities)
    state.fieldOverDensity = b / state.densities[:, None]
    return system, config, driver
