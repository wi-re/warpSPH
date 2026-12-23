"""Price & Monaghan (2004), Paper I, Figures 2 and 3 initial conditions."""
import math
import operator

import torch
from warpSPHCore import KernelFunctions, SupportScheme, get_torch_precision

from ..configurations.simulationConfig import buildConfig
from ..systems.pm04 import GAMMA, K_MIN, MU, PM04State, PM04System
from ..utils.domain import buildDomainDescription


FIGURE_PARTICLES = 804
FIGURE_LEFT_SPACING = 0.0007
SWITCH_PARTICLES = 800
SWITCH_LEFT_SPACING = 0.00075
SWITCH_GAMMA = 5 / 3
_RHO_L = 1.
_FIXED_PER_FACE = 6


def _smoothedDensity(x, width, rhoRight):
    # Eq. (66), evaluated without overflow in either far field.
    tail = math.exp(-abs(x / width))
    left = (tail if x >= 0 else 1.) / (1. + tail)
    return rhoRight + (_RHO_L - rhoRight) * left


def _positions(dx, width, rhoRight):
    x = [-0.5 + dx / 2, -0.5 + 1.5 * dx]
    while True:
        rho = _smoothedDensity(x[-1], width, rhoRight)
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


def switchOnPM04(n=SWITCH_PARTICLES, *, device='cpu'):
    """Sample the Paper I §7.3 switch-on fast shock and return (system, config).

    The 800-particle markers in Fig. 3 give a dense-side spacing of 0.00075.
    Other nominal resolutions scale this spacing by 800 / n and use Eq. (67).
    """
    return _switchOnPM04(n, device, _positions)


def _brioWuPM04(n, device, placeParticles, *, widthScale=1.):
    return _shockTubePM04(n, device, placeParticles, figureParticles=FIGURE_PARTICLES,
                          figureSpacing=FIGURE_LEFT_SPACING, rhoRight=0.125,
                          normalField=0.75, transverseRight=-1., gamma=GAMMA, widthScale=widthScale)


def _switchOnPM04(n, device, placeParticles, *, widthScale=1.):
    return _shockTubePM04(n, device, placeParticles, figureParticles=SWITCH_PARTICLES,
                          figureSpacing=SWITCH_LEFT_SPACING, rhoRight=0.2,
                          normalField=1., transverseRight=0., gamma=SWITCH_GAMMA, widthScale=widthScale)


def _shockTubePM04(n, device, placeParticles, *, figureParticles, figureSpacing,
                   rhoRight, normalField, transverseRight, gamma, widthScale):
    n = operator.index(n)
    if n <= 0:
        raise ValueError('n must be a positive nominal particle count')
    dtype = get_torch_precision()
    if dtype != torch.float64:
        raise ValueError('Paper I shock tubes require warpSPHCore_PRECISION=float64')
    device = torch.device(device)
    domain = buildDomainDescription(1., 1, periodic=False, device=device, dtype=dtype)
    dx = figureSpacing * figureParticles / n
    mass = _RHO_L * dx
    # By default d in Eq. (66) is half the nominal low-density separation.
    width = widthScale * (mass / (2 * rhoRight))
    coordinates = placeParticles(dx, width, rhoRight)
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
    rho = rhoRight + (_RHO_L - rhoRight) * left
    u_left = 1. / ((gamma - 1) * _RHO_L)
    u_right = 0.1 / ((gamma - 1) * rhoRight)
    u = u_right + (u_left - u_right) * left
    transverse = (1 - transverseRight) * left + transverseRight
    field = torch.stack((x.new_full(x.shape, normalField), transverse, torch.zeros_like(x)), dim=1)
    # Eq. (10), with identically zero initial velocity.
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
        dissipation=x.new_full(x.shape, K_MIN), fixed=fixed, gamma=gamma)
    return PM04System(state=state, domain=domain), config
