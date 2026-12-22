"""A compact transported magnetic vortex on the periodic unit square.

Balsara (2004), section VI, equations 6.1–6.5 give the radial balance
for a Gaussian vortex. This variant takes equal rotational and Alfvén
velocities, a compact angular velocity, and unit total pressure. For
rho = mu = 1, magnetic tension exactly supplies the centripetal acceleration.
"""

from dataclasses import dataclass
import math
from typing import ClassVar

import torch
from warpSPHCore import DomainDescription, KernelFunctions
from warpSPHCore.math import periodic_difference

from .spmhd import periodicSPMHD


VORTEX_KERNELS = {'cubic': KernelFunctions.CubicSpline, 'wendland2': KernelFunctions.Wendland2}


@dataclass(frozen=True)
class MagneticVortex:
    domain: DomainDescription
    boost: float
    radius: ClassVar[float] = 0.3
    peakSpeed: ClassVar[float] = 0.2

    def offset(self, positions, time):
        """Minimum-image displacement from the advected vortex center."""
        center = time * positions.new_tensor((self.boost, 0.))
        length = (self.domain.max - self.domain.min).to(positions)
        return periodic_difference(positions, center, self.domain.periodic, length)

    def reference(self, positions, time):
        """Return physical primitives with three-component velocity and field."""
        delta = self.offset(positions, time)
        rSquared = delta.square().sum(dim=-1)
        # The maximum of r(1 - r²/R²)^4 is at r = R/3.
        omega0 = self.peakSpeed / ((self.radius / 3) * (8 / 9)**4)
        omega = omega0 * (1 - rSquared / self.radius**2).clamp_min(0).pow(4)
        x, y = delta.unbind(dim=-1)
        field = omega[..., None] * torch.stack((-y, x, torch.zeros_like(x)), dim=-1)
        velocity = field + positions.new_tensor((self.boost, 0., 0.))
        pressure = 1 - 0.5 * field.square().sum(dim=-1)
        return dict(velocity=velocity, field=field, pressure=pressure, density=torch.ones_like(pressure))


def vortexSPMHD(nx, *, model, device='cpu', boost=1.,
                kernel=KernelFunctions.CubicSpline, verletScale=1.2):
    """Seed the exact vortex on the existing equal-mass 2D lattice."""
    if not math.isfinite(boost):
        raise ValueError('Vortex boost must be finite')
    if model.gamma != 5 / 3 or model.mu != 1.:
        raise ValueError('The magnetic vortex uses gamma=5/3 and mu=1')
    if model.volumeDensity not in (None, 1.):
        raise ValueError('The magnetic vortex requires volumeDensity to be 1 or None')
    if kernel not in VORTEX_KERNELS.values():
        raise ValueError('The magnetic vortex supports the cubic spline and Wendland C2 kernels')
    system, config, driver = periodicSPMHD('uniform', nx, dim=2, model=model, device=device,
                                          kernel=kernel, verletScale=verletScale)
    vortex = MagneticVortex(config.domain, boost)
    state = system.state
    exact = vortex.reference(state.positions, 0.)
    state.velocities = exact['velocity']
    # The lattice already has calibrated summation density. Recover the
    # prescribed physical pressure and B with the actual summed values.
    state.internalEnergies = exact['pressure'] / ((model.gamma - 1) * state.densities)
    state.fieldOverDensity = exact['field'] / state.densities[:, None]
    return system, config, driver, vortex
