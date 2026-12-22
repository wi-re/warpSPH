"""Price & Monaghan (2004) and Tricco, Price & Bate (2016), fixed h.

Core supplies all kernel derivatives, periodic images and neighbor reductions.
The only spatial components of a 3-vector are its first domain.dim entries.
"""
from typing import NamedTuple

import torch
from warpSPHCore import (GradientScheme, OperationProperties, SupportScheme,
                         WarpOperation, buildVerletList, warpOperation)

from ...configurations.compute import neighborSearchOptions
from ..density import computeDensities


class VolumeConstraint(NamedTuple):
    densityScale: torch.Tensor
    weights: torch.Tensor
    exponent: float = 1.


def refreshDensity(system, config, *, volumeDensity=None, volumeExponent=1.):
    state = system.state
    system.adjacency = buildVerletList(
        state, config.domain, config.verletScale, SupportScheme.SuperSymmetric,
        system.adjacency, **neighborSearchOptions(config))
    density = computeDensities(state, config, None, system.adjacency)
    if volumeDensity is None:
        state.densities = density
        return None
    # With w_i=m_i/ρraw_i and V*=Σm/ρmean, scale raw densities by (Σw / V*)^χ.
    # A common scaling leaves the normalized volume weights unchanged.
    rawVolume = state.masses / density
    totalVolume = rawVolume.sum()
    densityScale = totalVolume * volumeDensity / state.masses.sum()
    if volumeExponent != 1.:
        densityScale = densityScale.pow(volumeExponent)
    state.densities = density * densityScale
    return VolumeConstraint(densityScale, rawVolume / totalVolume, volumeExponent)


def fastBound(state, sound, mu):
    """Perpendicular fast speed bounds all propagation directions."""
    return (sound.square() + state.magneticField.square().sum(1) / (mu * state.densities)).sqrt()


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


def fieldPerturbation(field, referenceField):
    """Subtract fixed scalar components without constructing a host tensor in a stage."""
    return torch.stack([component - reference for component, reference in
                        zip(field.unbind(1), referenceField)], dim=1)


def stressAcceleration(system, config, pressure, mu, *, referencePressure=0.,
                       referenceField=(0., 0., 0.), volumeConstraint=None):
    """Tricco (2023) eqs. 36–37, with an optional energy-paired uniform reference.

    The local reference formulation uses (B-B0) ⊗ B and pressure
    P-P0 + (|B|²-|B0|²)/(2μ). The induction and thermal equations stay
    unchanged. They pair with u + P0/ρ + |B-B0|²/(2μρ) in the energy budget.
    """
    s = system.state
    b = s.magneticField
    if referencePressure:
        pressure = pressure - referencePressure
    if any(referenceField):
        deltaB = fieldPerturbation(b, referenceField)
        magneticPressure = (deltaB * (b - 0.5 * deltaB)).sum(1) / mu
    else:
        deltaB = b
        magneticPressure = b.square().sum(1) / (2 * mu)
    if volumeConstraint is not None:
        # Adjoint of subtracting χ times the mean dilation, with raw B induction.
        meanEffectivePressure = (volumeConstraint.weights * (pressure - magneticPressure)).sum()
        if volumeConstraint.exponent != 1.:
            meanEffectivePressure = volumeConstraint.exponent * meanEffectivePressure
        pressure = pressure - meanEffectivePressure
    isotropic = pressure + magneticPressure
    stress = deltaB[:, :, None] * b[:, None, :config.dim] / mu
    stress.diagonal(dim1=1, dim2=2).sub_(isotropic[:, None])
    # Core contracts only the first entry for a tensor divergence in 1D.
    # Each physical row is a spatial vector even when the tensor is rectangular.
    rows = [_derivative(system, config, row, WarpOperation.Divergence,
                        GradientScheme.Symmetric).reshape(-1) for row in stress.unbind(1)]
    acceleration = torch.stack(rows, dim=1) / s.densities[:, None]
    if volumeConstraint is not None:
        # dV/dx differentiates raw summation density. The symmetric Core
        # operator uses normalized densities twice, so restore one scale.
        acceleration = acceleration * volumeConstraint.densityScale
    return acceleration


def tensileAcceleration(system, config, model):
    """Iwasaki (2015), eq. 2. Nonconservative, using the force divergence."""
    div = divergenceB(system, config, symmetric=True)
    return -(model.tensileCorrection / model.mu) * system.state.fieldOverDensity * div[:, None]


def induction(system, config, *, volumeConstraint=None):
    """Return D(B/rho)/Dt and div v from the same mass-weighted gradient."""
    s = system.state
    # Core's Difference weight is normally m_j/rho_j. Supply m_j explicitly,
    # then divide by rho_i to match the derivative of summation density.
    gradient = _derivative(system, config, s.velocities, WarpOperation.Gradient,
                           GradientScheme.Difference, referenceVolumes=s.masses)
    gradient = gradient / s.densities[:, None, None]
    dq = (gradient * s.fieldOverDensity[:, None, :config.dim]).sum(2)
    divV = gradient.diagonal(dim1=1, dim2=2).sum(1)
    if volumeConstraint is not None:
        rawDivV = divV * volumeConstraint.densityScale
        meanDilation = (volumeConstraint.weights * rawDivV).sum()
        if volumeConstraint.exponent != 1.:
            meanDilation = volumeConstraint.exponent * meanDilation
        # The weighted dilation is d(log densityScale)/dt. It cancels in
        # dB/dt = d(ρq)/dt, leaving the raw physical induction law.
        dq = dq * volumeConstraint.densityScale - meanDilation * s.fieldOverDensity
        divV = rawDivV - meanDilation
    return dq, divV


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
