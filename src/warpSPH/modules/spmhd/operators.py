"""Price & Monaghan (2004) and Tricco, Price & Bate (2016), fixed h.

Core supplies all kernel derivatives, periodic images and neighbor reductions.
The only spatial components of a 3-vector are its first domain.dim entries.
"""
import torch
from warpSPHCore import (GradientScheme, OperationProperties, SupportScheme,
                         WarpOperation, buildVerletList, warpOperation)

from ...configurations.compute import neighborSearchOptions
from ..density import computeDensities
from ..eos import idealGasEOS


def refreshDensity(system, config):
    state = system.state
    system.adjacency = buildVerletList(
        state, config.domain, config.verletScale, SupportScheme.SuperSymmetric,
        system.adjacency, **neighborSearchOptions(config))
    state.densities = computeDensities(state, config, None, system.adjacency)


def fastBound(state, sound, mu):
    """Perpendicular fast speed bounds all propagation directions."""
    return (sound.square() + state.magneticField.square().sum(1) / (mu * state.densities)).sqrt()


def timestepLimit(state, config, model):
    """Smooth-flow bound, including cleaning transport and explicit damping."""
    sound = idealGasEOS(None, state.internalEnergies, None, state.densities, model.gamma)[3]
    speed = fastBound(state, sound, model.mu)
    h = state.supports / 2  # cubic spline compact radius = 2h
    rate = (speed + state.velocities.norm(dim=1)) / h
    if model.cleaningSigma is not None:
        rate = torch.maximum(rate, model.cleaningSigma * speed / h)
    return config.cflFactor / rate.amax()


def _derivative(system, config, values, operation, mode, **kwargs):
    return warpOperation(
        system.state, OperationProperties(kernel=config.kernel, operation=operation,
            supportMode=SupportScheme.SuperSymmetric, gradientMode=mode),
        queryValues=values.contiguous(), domain=config.domain,
        adjacency=system.adjacency, **kwargs)


def divergenceB(system, config, *, symmetric=False):
    """Difference for cleaning. Symmetric for the monopole term in the force."""
    return _derivative(system, config, system.state.magneticField[:, :config.dim],
                       WarpOperation.Divergence,
                       GradientScheme.Symmetric if symmetric else GradientScheme.Difference,
                       consistentDivergence=not symmetric).reshape(-1)


def stressAcceleration(system, config, pressure, mu):
    """Tricco (2023), eqs. 36–37. No nonconservative tensile correction."""
    s = system.state
    b = s.magneticField
    isotropic = pressure + b.square().sum(1) / (2 * mu)
    stress = b[:, :, None] * b[:, None, :config.dim] / mu
    stress.diagonal(dim1=1, dim2=2).sub_(isotropic[:, None])
    rows = [_derivative(system, config, row, WarpOperation.Divergence,
                        GradientScheme.Symmetric).reshape(-1) for row in stress.unbind(1)]
    return torch.stack(rows, dim=1) / s.densities[:, None]


def induction(system, config):
    """Return D(B/rho)/Dt and div v from the same mass-weighted gradient."""
    s = system.state
    # Core's Difference weight is normally m_j/rho_j. Supply m_j explicitly,
    # then divide by rho_i to match the derivative of summation density.
    gradient = torch.stack([
        _derivative(system, config, component, WarpOperation.Gradient,
                    GradientScheme.Difference, referenceVolumes=s.masses).reshape(-1, config.dim)
        for component in s.velocities.unbind(1)
    ], dim=1) / s.densities[:, None, None]
    return ((gradient * s.fieldOverDensity[:, None, :config.dim]).sum(2),
            gradient.diagonal(dim1=1, dim2=2).sum(1))


def clean(system, config, speed, divV, sigma):
    """Conjugate cleaning, Tricco et al. (2016), eqs. 14, 17, 18 and 21."""
    s = system.state
    psi = speed * s.cleaning
    grad = _derivative(system, config, psi, WarpOperation.Gradient,
                       GradientScheme.Symmetric).reshape(-1, config.dim)
    dq = -torch.nn.functional.pad(grad, (0, 3 - config.dim)) / s.densities[:, None]
    decay = sigma * speed / (0.5 * s.supports)
    dphi = -speed * divergenceB(system, config) - s.cleaning * (decay + 0.5 * divV)
    return dq, dphi
