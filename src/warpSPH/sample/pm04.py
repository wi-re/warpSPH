"""Price & Monaghan (2004), Paper I, Figure 2 Brio–Wu initial conditions."""
import math
import operator

import torch
from warpSPHCore import KernelFunctions, SupportScheme, get_torch_precision

from ..configurations.simulationConfig import buildConfig
from ..systems.pm04 import GAMMA, K_MIN, MU, PM04State, PM04System
from ..utils.domain import buildDomainDescription


FIGURE_PARTICLES = 804
FIGURE_LEFT_SPACING = 0.0007
_RHO_L, _RHO_R = 1., 0.125
_FIXED_PER_FACE = 6


def _smoothedDensity(x, width):
    # Eq. (66), evaluated without overflow in either far field.
    tail = math.exp(-abs(x / width))
    left = (tail if x >= 0 else 1.) / (1. + tail)
    return _RHO_R + (_RHO_L - _RHO_R) * left


def _positions(dx, width):
    x = [-0.5 + dx / 2, -0.5 + 1.5 * dx]
    while True:
        rho = _smoothedDensity(x[-1], width)
        # Eq. (67) fixes the centered span. Adjacent gaps on the right
        # can alternate even where the density and centered span are uniform.
        next_x = x[-2] + 2 * _RHO_L * dx / rho
        if next_x > 0.5:
            return x
        x.append(next_x)


def brioWuPM04(n=FIGURE_PARTICLES, *, device='cpu'):
    """Sample Paper I §§7.1 and 7.3 and return ``(system, config)``.

    The dense-side spacing and first half-cell follow the particle markers
    in Fig. 2. Other nominal resolutions scale that spacing by 804 / n.
    The exact count is set by Eq. (67) and the right domain face.
    """
    return _brioWuPM04(n, device, _positions)


def _brioWuPM04(n, device, placeParticles):
    n = operator.index(n)
    if n <= 0:
        raise ValueError('n must be a positive nominal particle count')
    dtype = get_torch_precision()
    if dtype != torch.float64:
        raise ValueError('Paper I Brio–Wu requires warpSPHCore_PRECISION=float64')
    device = torch.device(device)
    domain = buildDomainDescription(1., 1, periodic=False, device=device, dtype=dtype)
    dx = FIGURE_LEFT_SPACING * FIGURE_PARTICLES / n
    mass = _RHO_L * dx
    width = mass / (2 * _RHO_R)  # Half the nominal low-density separation, d in Eq. (66).
    coordinates = placeParticles(dx, width)
    count = len(coordinates)
    if (count <= 2 * _FIXED_PER_FACE or coordinates[_FIXED_PER_FACE - 1] >= 0
            or coordinates[-_FIXED_PER_FACE] <= 0):
        raise ValueError('The resolution must leave six particles on each boundary and an interior')
    config, _ = buildConfig(
        nx=count, dx=dx, n_h=3., dim=1, domain=domain, device=device, dtype=dtype,
        kernel=KernelFunctions.CubicSpline, supportMode=SupportScheme.KernelMeanSymmetric,
        cflFactor=0.8, verletScale=1.2)
    config.supportVolumeClamp = 'off'

    x = torch.tensor(coordinates, device=device, dtype=dtype)
    left = torch.sigmoid(-x / width)
    rho = _RHO_R + (_RHO_L - _RHO_R) * left
    u_left = 1. / ((GAMMA - 1) * _RHO_L)
    u_right = 0.1 / ((GAMMA - 1) * _RHO_R)
    u = u_right + (u_left - u_right) * left
    field = torch.stack((x.new_full(x.shape, 0.75), 2 * left - 1., torch.zeros_like(x)), dim=1)
    # Eq. (10), with identically zero velocity in Fig. 2.
    energy = u + field.square().sum(dim=1) / (2 * MU * rho)
    ids = torch.arange(count, dtype=torch.int32, device=device)
    fixed = torch.zeros(count, dtype=torch.bool, device=device)
    fixed[:_FIXED_PER_FACE] = True
    fixed[-_FIXED_PER_FACE:] = True
    state = PM04State(
        positions=x[:, None], velocities=torch.zeros_like(field),
        supports=3 * mass / rho, masses=x.new_full(x.shape, mass), densities=rho,
        kinds=torch.zeros_like(ids), materials=torch.zeros_like(ids), UIDs=ids, UIDcounter=count,
        specificTotalEnergies=energy, magneticField=field,
        dissipation=x.new_full(x.shape, K_MIN), fixed=fixed)
    return PM04System(state=state, domain=domain), config
