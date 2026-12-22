"""Oblique, low-beta linear magnetosonic waves on a periodic unit square."""
from dataclasses import dataclass
import math

import torch

from ..configurations.spmhd import SPMHDConfig
from ..modules.spmhd import refreshDensity
from .spmhd import periodicSPMHD


@dataclass(frozen=True)
class MagnetosonicMode:
    family: str
    wavevector: torch.Tensor
    normal: torch.Tensor
    transverse: torch.Tensor
    backgroundField: torch.Tensor
    velocityAmplitude: torch.Tensor
    fieldAmplitude: torch.Tensor
    densityAmplitude: float
    speed: float
    gamma: float

    @property
    def period(self):
        return 2 * math.pi / (float(self.wavevector.norm()) * self.speed)

    def phase(self, positions, time):
        return positions @ self.wavevector - 2 * math.pi * time / self.period

    def reference(self, positions, time):
        """Return linear perturbations about rho=P=1, v=0 and the uniform field."""
        wave = self.phase(positions, time).cos()
        density = self.densityAmplitude * wave
        return dict(density=density, pressure=self.gamma * density,
                    velocity=wave[:, None] * self.velocityAmplitude,
                    field=wave[:, None] * self.fieldAmplitude)


def magnetosonicMode(family, model, positions):
    """Cartesian polarization derived from Stone et al. (2008), eqs. A8–A12."""
    if family not in ('slow', 'fast'):
        raise ValueError(f'Unknown magnetosonic wave family {family!r}')
    # The winding numbers set the spatial orientation independently of B.
    wavevector = positions.new_tensor([1., 2.]) * (2 * math.pi)
    normal = positions.new_tensor([1., 2., 0.]) / math.sqrt(5)
    tangent = positions.new_tensor([-2., 1., 0.]) / math.sqrt(5)
    transverse = 0.6 * tangent + positions.new_tensor([0., 0., 0.8])
    # Unit density and pressure. Equal normal and transverse field components
    # put B at 45 degrees to k and give |B|^2 / (2 mu) = 8.
    bn = bt = math.sqrt(8 * model.mu)
    backgroundField = bn * normal + bt * transverse
    # Eliminate rho, P and Bt from the linear primitive equations. The
    # remaining two equations for (vn, vt) form a symmetric c^2 eigenproblem.
    a2 = model.gamma
    coupling = -bn * bt / model.mu
    matrix = positions.new_tensor([[a2 + bt * bt / model.mu, coupling],
                                   [coupling, bn * bn / model.mu]])
    speedsSquared, basis = torch.linalg.eigh(matrix)
    branch = 0 if family == 'slow' else 1
    speed = math.sqrt(float(speedsSquared[branch]))
    densityAmplitude = 1e-3
    vn = speed * densityAmplitude
    vt = vn * basis[1, branch] / basis[0, branch]
    velocityAmplitude = vn * normal + vt * transverse
    fieldAmplitude = ((bt * vn - bn * vt) / speed) * transverse
    return MagnetosonicMode(family, wavevector, normal, transverse,
                            backgroundField, velocityAmplitude, fieldAmplitude,
                            densityAmplitude, speed, model.gamma)


def obliqueSPMHD(family, nx=32, *, model=SPMHDConfig(), device='cpu'):
    """Seed an equal-mass displacement wave using the existing 2D periodic setup."""
    system, config, driver = periodicSPMHD('uniform', nx, dim=2, model=model, device=device)
    state = system.state
    mode = magnetosonicMode(family, model, state.positions)
    # -div(displacement) is the leading-order fractional density perturbation.
    displacement = -mode.densityAmplitude * mode.phase(state.positions, 0).sin() / mode.wavevector.norm()
    state.positions = state.positions + displacement[:, None] * mode.normal[:2]
    refreshDensity(system, config)
    exact = mode.reference(state.positions, 0)
    state.velocities = exact['velocity']
    state.fieldOverDensity = (mode.backgroundField + exact['field']) / state.densities[:, None]
    # The actual summation density sets P=rho^gamma and uniform entropy.
    # Its finite-resolution departure from the continuum seed is measured at t=0.
    state.internalEnergies = state.densities.pow(model.gamma - 1) / (model.gamma - 1)
    return system, config, driver, mode
