"""Particle rates for the NDSPMHD v2.1 cubic-spline 1D shock fixtures.

The implementation follows the release configuration for 1D Cartesian,
thermal energy, separate grad-h weights and the selected magnetic variable.
Equations and notation are described in Price (2012), arXiv:1012.1885.
"""
import math
from typing import NamedTuple

import torch

from ...systems.nd21 import ALPHA_MIN, ALPHA_U, ND21Config


_VISCOSITY_BETA = 2.
_SWITCH_DECAY = 0.1
_DEFAULT_CONFIG = ND21Config()
_MIN_SIGNAL = 1.e-10
_UNCONSTRAINED = 1.e6


class ND21Rates(NamedTuple):
    dvx: torch.Tensor
    dvy: torch.Tensor
    dbx: torch.Tensor
    dby: torch.Tensor
    den: torch.Tensor
    dalpha: torch.Tensor
    drho: torch.Tensor
    dh: torch.Tensor
    dtCourant: torch.Tensor
    dtForce: torch.Tensor
    dtAV: torch.Tensor
    dvz: torch.Tensor | None = None
    dbz: torch.Tensor | None = None
    dalphaB: torch.Tensor | None = None


def nd21Rates(state, pairs, *, config=_DEFAULT_CONFIG, nReal=None, drho=None, dh=None):
    """Evaluate the selected release equations on the density solver's state.

    The state includes any ghosts and ``pairs`` covers both directed rows for
    each physical interaction, without ghost-only pairs. Its derivatives
    are radial, before the grad-h factor. The first nReal rows are evolved.
    ``state.omega`` stores Ω and ``state.en`` stores specific thermal energy.
    Field rates differentiate the native variables B or B/ρ.
    Time limits exclude the input Courant and force multipliers. The leapfrog
    does not use the separately reported artificial-dissipation limit.
    """
    if config.imhd not in (1, 11) or config.iavlimB not in (0, 2):
        raise ValueError('NDSPMHD 1D shock rates require imhd 1 or 11 and iavlimB 0 or 2')
    if config.imagforce not in (2, 5):
        raise ValueError('NDSPMHD 1D shock rates require imagforce 2 or 5')
    i, j = pairs.i, pairs.j
    dx, distance = pairs.dx, pairs.distance
    radialI, radialJ = pairs.gradWi, pairs.gradWj
    normal = dx / distance
    rho, h, m = state.rho, state.h, state.m
    real = slice(nReal)
    invRho = rho.reciprocal()
    invOmega = state.omega.reciprocal()
    vx, vy, vz, u = state.vx, state.vy, state.vz, state.en
    bx, by, bz = state.magneticField(config)
    dxv = vx[i] - vx[j]
    dyv = vy[i] - vy[j]
    dzv = vz[i] - vz[j]
    approach = dxv * normal
    gradI = radialI * invOmega[i]
    gradJ = radialJ * invOmega[j]
    gradMean = 0.5 * (gradI + gradJ)

    pressure = state.pressure(config)
    sound = (config.gamma * pressure / rho).sqrt()
    field2 = bx.square() + by.square() + bz.square()
    wave2 = sound.square() + field2 * invRho
    projI, projJ = bx[i] * normal, bx[j] * normal
    discriminantI = wave2[i].square() - 4 * (sound[i] * projI).square() * invRho[i]
    discriminantJ = wave2[j].square() - 4 * (sound[j] * projJ).square() * invRho[j]
    fastI = (0.5 * (wave2[i] + discriminantI.sqrt())).sqrt()
    fastJ = (0.5 * (wave2[j] + discriminantJ.sqrt())).sqrt()

    # The release averages reciprocal densities and grad-h-corrected radial
    # gradients for dissipation. Only viscosity is gated to approaching pairs.
    invDensityMean = 0.5 * (invRho[i] + invRho[j])
    alphaPair = 0.5 * (state.alpha[i] + state.alpha[j])
    viscousSpeed = 0.5 * (fastI + fastJ - _VISCOSITY_BETA * approach).clamp_min(0.)
    magneticSpeed = 0.5 * (fastI + fastJ) + approach.abs()
    thermalSpeed = ((pressure[i] - pressure[j]).abs() * invDensityMean).sqrt()
    viscousWeight = viscousSpeed * invDensityMean * gradMean
    thermalWeight = thermalSpeed * invDensityMean * gradMean
    magneticWeight = magneticSpeed * invDensityMean * gradMean
    viscousCoefficient = torch.where(approach < 0, alphaPair * viscousWeight * (-approach), 0.)
    dvxViscous = -m[j] * viscousCoefficient * normal
    projectionJump = vx[i] * normal - vx[j] * normal
    kineticHeat = torch.where(approach < 0, -alphaPair * 0.5 * projectionJump.square(), 0.)
    deltaBx, deltaBy, deltaBz = bx[i] - bx[j], by[i] - by[j], bz[i] - bz[j]
    if config.iavlimB == 2:
        alphaBPair = 0.5 * (state.alphaB[i] + state.alphaB[j])
    else:
        alphaBPair = config.alphaBMin
    magneticJump2 = deltaBx.square() + deltaBy.square() + deltaBz.square()
    magneticHeat = -alphaBPair * 0.5 * magneticJump2 * invDensityMean
    exchange = ALPHA_U * (u[i] - u[j])
    heat = m[j] * (viscousWeight * kineticHeat + thermalWeight * exchange + magneticWeight * magneticHeat)

    # Both forces use the same conservative gas and magnetic pressure terms.
    inverseSquare = invRho.square()
    pressureOverRho2 = pressure * inverseSquare
    pressureTerm = pressureOverRho2[i] * gradI + pressureOverRho2[j] * gradJ
    magneticOverRho2 = field2 * inverseSquare
    magneticPressure = 0.5 * (magneticOverRho2[i] * gradI + magneticOverRho2[j] * gradJ)
    bxOverRho, byOverRho, bzOverRho = bx * invRho, by * invRho, bz * invRho
    projectionOverRhoI, projectionOverRhoJ = bxOverRho[i] * normal, bxOverRho[j] * normal
    if config.imagforce == 5:
        # Morris' difference of anisotropic stresses, with the average
        # corrected radial gradient and no global stress offset. Reversing
        # the pair preserves this term's sign.
        rhoProduct = rho[i] * rho[j]
        stressX = gradMean * (bx[j] * projJ - bx[i] * projI) / rhoProduct
        stressY = gradMean * (by[j] * projJ - by[i] * projI) / rhoProduct
        stressZ = gradMean * (bz[j] * projJ - bz[i] * projI) / rhoProduct
    else:
        stress = (0.5 * field2 - pressure).amax().clamp_min(config.backgroundBx)
        stressX = ((bxOverRho[i] * projectionOverRhoI - (stress * normal) * inverseSquare[i]) * gradI
                   + (bxOverRho[j] * projectionOverRhoJ - (stress * normal) * inverseSquare[j]) * gradJ)
        stressY = ((byOverRho[i] * projectionOverRhoI) * gradI
                   + (byOverRho[j] * projectionOverRhoJ) * gradJ)
        stressZ = ((bzOverRho[i] * projectionOverRhoI) * gradI
                   + (bzOverRho[j] * projectionOverRhoJ) * gradJ)
    axPair = (dvxViscous - m[j] * pressureTerm * normal) + m[j] * (stressX - magneticPressure * normal)
    ayPair = m[j] * stressY
    azPair = m[j] * stressZ

    # Assemble the terms proportional to rho*d(B/rho)/dt. The direct B
    # variable acquires the B*(d rho/dt)/rho term after accumulation.
    resistiveWeight = alphaBPair * magneticWeight
    resistiveBx = resistiveWeight * (deltaBx * invDensityMean)
    resistiveBy = resistiveWeight * (deltaBy * invDensityMean)
    resistiveBz = resistiveWeight * (deltaBz * invDensityMean)
    bxPair = rho[i] * m[j] * resistiveBx - m[j] * (dxv * projectionOverRhoI) * gradI
    byPair = rho[i] * m[j] * resistiveBy - m[j] * (dyv * projectionOverRhoI) * gradI
    bzPair = rho[i] * m[j] * resistiveBz - m[j] * (dzv * projectionOverRhoI) * gradI

    accumulated = rho.new_zeros((len(rho), 7)).index_add(
        0, i, torch.stack((axPair, ayPair, azPair, bxPair, byPair, bzPair, heat), dim=1))
    ax, ay, az, bxRate, byRate, bzRate, thermalRate = accumulated[real].unbind(dim=1)

    # In the selected density-summation formulation d rho/dt comes from the
    # density evaluation. The standalone pair fallback uses its same normal.
    if drho is None:
        densityNormal = dx / (distance + torch.finfo(distance.dtype).eps)
        rawDensityRate = m[j] * (dxv * densityNormal) * radialI
        drho = torch.zeros_like(rho).index_add(0, i, rawDensityRate) * invOmega
    drho = drho[real]
    if dh is None:
        dh = (-h[real] / rho[real]) * drho
    else:
        dh = dh[real]

    if config.imhd == 11:
        bxRate = bxRate + bxOverRho[real] * drho
        byRate = byRate + byOverRho[real] * drho
        bzRate = bzRate + bzOverRho[real] * drho
    else:
        bxRate = bxRate * invRho[real]
        byRate = byRate * invRho[real]
        bzRate = bzRate * invRho[real]
    thermalRate = thermalRate + pressureOverRho2[real] * drho
    decay = _SWITCH_DECAY * wave2[real].sqrt() / h[real]
    alpha = state.alpha[real]
    compression = (drho * invRho[real]).clamp_min(0.) * (2. - alpha)
    switchScale = math.log(4.) / math.log((config.gamma + 1.) / (config.gamma - 1.))
    alphaRate = (ALPHA_MIN - alpha) * decay + switchScale * compression

    if config.iavlimB == 2:
        alphaBRate = _resistivitySwitch(state, i, (deltaBx, deltaBy, deltaBz),
                                        normal, m[j], gradMean, invRho[real],
                                        decay, config.alphaBMin, real)
        avAlpha = torch.maximum(alphaPair, alphaBPair).clamp_min(ALPHA_U)
    else:
        alphaBRate = torch.zeros_like(alphaRate)
        avAlpha = alphaPair.clamp_min(max(ALPHA_U, config.alphaBMin))

    courantSignal = torch.maximum(viscousSpeed, magneticSpeed)
    courantSignal = torch.maximum(courantSignal, 0.5 * (fastI + fastJ + _VISCOSITY_BETA * approach.abs()))
    inverseSignal = courantSignal.reciprocal()
    courantPair = torch.minimum(h[i] * inverseSignal, h[j] * inverseSignal)
    courantPair = torch.where(courantSignal > _MIN_SIGNAL, courantPair, _UNCONSTRAINED)
    dtCourant = torch.cat((rho.new_full((1,), _UNCONSTRAINED), courantPair)).amin()
    avSignal = avAlpha * viscousSpeed
    avPair = torch.minimum(h[i] / avSignal, h[j] / avSignal)
    huge = torch.finfo(rho.dtype).max
    avPair = torch.where(avSignal > _MIN_SIGNAL, avPair, huge)
    dtAV = torch.cat((rho.new_full((1,), huge), avPair)).amin()

    fixed = state.fixed[real]
    forceOverH = (ax.square() + ay.square() + az.square()).sqrt() / h[real]
    forceOverH = torch.where(fixed, 0., forceOverH).amax()
    dtForce = torch.where(forceOverH > 0., forceOverH.reciprocal().sqrt(), _UNCONSTRAINED)

    rates = (ax, ay, bxRate, byRate, thermalRate, alphaRate, drho, dh, az, bzRate, alphaBRate)
    rates = tuple(torch.where(fixed, 0., rate) for rate in rates)
    return ND21Rates(*rates[:8], dtCourant, dtForce, dtAV, *rates[8:])


def _resistivitySwitch(state, i, deltaB, normal, mass, grad, inverseRho, decay, alphaBMin, real):
    # The release uses the difference curl and divergence with the same
    # average radial gradient as dissipation. The cross product delta B × n
    # has components (0, delta Bz*n, -delta By*n) in the 1D geometry.
    dx, dy, dz = deltaB
    curlY = mass * (dz * normal) * grad
    curlZ = mass * (-dy * normal) * grad
    divB = -mass * (dx * normal) * grad
    fieldGradient = state.rho.new_zeros((len(state.rho), 3)).index_add(
        0, i, torch.stack((curlY, curlZ, divB), dim=1))
    jy, jz, divB = (fieldGradient[real] * inverseRho[:, None]).unbind(dim=1)
    sourceJ = ((jy.square() + jz.square()) * inverseRho).sqrt()
    sourceDivB = 10 * divB.abs() * inverseRho.sqrt()
    alphaB = state.alphaB[real]
    source = torch.maximum(sourceJ, sourceDivB) * (2. - alphaB)
    return (alphaBMin - alphaB) * decay + source
