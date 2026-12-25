"""Particle rates for the NDSPMHD v2.1 ``mshk1.in`` reference fixture.

The implementation follows the release configuration for 1D Cartesian,
thermal energy, separate grad-h weights and direct magnetic field evolution.
Equations and notation are described in Price (2012), arXiv:1012.1885.
"""
import math
from typing import NamedTuple

import torch

from ...systems.nd21 import ALPHA_B, ALPHA_MIN, ALPHA_U, BACKGROUND_BX, GAMMA


_VISCOSITY_BETA = 2.
_SWITCH_DECAY = 0.1
_SWITCH_SCALE = math.log(4.) / math.log((GAMMA + 1.) / (GAMMA - 1.))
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


def nd21Rates(state, pairs, *, nReal=None, drho=None, dh=None):
    """Evaluate the selected release equations on the density solver's state.

    The state includes any ghosts and ``pairs`` covers both directed rows for
    each physical interaction, without ghost-only pairs. Its derivatives
    are radial, before the grad-h factor. The first nReal rows are evolved.
    ``state.omega`` stores Ω and ``state.en`` stores specific thermal energy.
    Time limits exclude the input Courant and force multipliers. The leapfrog
    does not use the separately reported artificial-dissipation limit.
    """
    i, j = pairs.i, pairs.j
    dx, distance = pairs.dx, pairs.distance
    radialI, radialJ = pairs.gradWi, pairs.gradWj
    normal = dx / distance
    rho, h, m = state.rho, state.h, state.m
    real = slice(nReal)
    invRho = rho.reciprocal()
    invOmega = state.omega.reciprocal()
    vx, vy, bx, by, u = state.vx, state.vy, state.bx, state.by, state.en
    dxv = vx[i] - vx[j]
    dyv = vy[i] - vy[j]
    approach = dxv * normal
    gradI = radialI * invOmega[i]
    gradJ = radialJ * invOmega[j]
    gradMean = 0.5 * (gradI + gradJ)

    # Gamma=2 and zero external or equilibrium pressure in this fixture.
    pressure = (GAMMA - 1.) * u * rho
    sound = (GAMMA * pressure / rho).sqrt()
    field2 = bx.square() + by.square()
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
    deltaBx, deltaBy = bx[i] - bx[j], by[i] - by[j]
    magneticHeat = -ALPHA_B * 0.5 * (deltaBx.square() + deltaBy.square()) * invDensityMean
    exchange = ALPHA_U * (u[i] - u[j])
    heat = m[j] * (viscousWeight * kineticHeat + thermalWeight * exchange + magneticWeight * magneticHeat)

    # Usual two-sided grad-h force with the executable's global isotropic
    # stress offset, in units with magnetic permeability one.
    inverseSquare = invRho.square()
    pressureOverRho2 = pressure * inverseSquare
    pressureTerm = pressureOverRho2[i] * gradI + pressureOverRho2[j] * gradJ
    magneticOverRho2 = field2 * inverseSquare
    magneticPressure = 0.5 * (magneticOverRho2[i] * gradI + magneticOverRho2[j] * gradJ)
    stress = (0.5 * field2 - pressure).amax().clamp_min(BACKGROUND_BX)
    bxOverRho, byOverRho = bx * invRho, by * invRho
    projectionOverRhoI, projectionOverRhoJ = bxOverRho[i] * normal, bxOverRho[j] * normal
    stressX = ((bxOverRho[i] * projectionOverRhoI - (stress * normal) * inverseSquare[i]) * gradI
               + (bxOverRho[j] * projectionOverRhoJ - (stress * normal) * inverseSquare[j]) * gradJ)
    stressY = ((byOverRho[i] * projectionOverRhoI) * gradI
               + (byOverRho[j] * projectionOverRhoJ) * gradJ)
    axPair = (dvxViscous - m[j] * pressureTerm * normal) + m[j] * (stressX - magneticPressure * normal)
    ayPair = m[j] * stressY

    # Assemble the terms proportional to rho*d(B/rho)/dt. The direct B
    # variable acquires the B*(d rho/dt)/rho term after accumulation.
    resistiveBx = (ALPHA_B * magneticWeight) * (deltaBx * invDensityMean)
    resistiveBy = (ALPHA_B * magneticWeight) * (deltaBy * invDensityMean)
    bxPair = rho[i] * m[j] * resistiveBx - m[j] * (dxv * projectionOverRhoI) * gradI
    byPair = rho[i] * m[j] * resistiveBy - m[j] * (dyv * projectionOverRhoI) * gradI

    accumulated = rho.new_zeros((len(rho), 5)).index_add(
        0, i, torch.stack((axPair, ayPair, bxPair, byPair, heat), dim=1))
    ax, ay, bxRate, byRate, thermalRate = accumulated.unbind(dim=1)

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

    bxRate = bxRate[real] + (bx[real] * invRho[real]) * drho
    byRate = byRate[real] + (by[real] * invRho[real]) * drho
    thermalRate = thermalRate[real] + pressureOverRho2[real] * drho
    decay = _SWITCH_DECAY * wave2[real].sqrt() / h[real]
    alpha = state.alpha[real]
    compression = (drho * invRho[real]).clamp_min(0.) * (2. - alpha)
    alphaRate = (ALPHA_MIN - alpha) * decay + _SWITCH_SCALE * compression

    courantSignal = torch.maximum(viscousSpeed, magneticSpeed)
    courantSignal = torch.maximum(courantSignal, 0.5 * (fastI + fastJ + _VISCOSITY_BETA * approach.abs()))
    inverseSignal = courantSignal.reciprocal()
    courantPair = torch.minimum(h[i] * inverseSignal, h[j] * inverseSignal)
    courantPair = torch.where(courantSignal > _MIN_SIGNAL, courantPair, _UNCONSTRAINED)
    dtCourant = torch.cat((rho.new_full((1,), _UNCONSTRAINED), courantPair)).amin()
    avSignal = alphaPair.clamp_min(max(ALPHA_U, ALPHA_B)) * viscousSpeed
    avPair = torch.minimum(h[i] / avSignal, h[j] / avSignal)
    huge = torch.finfo(rho.dtype).max
    avPair = torch.where(avSignal > _MIN_SIGNAL, avPair, huge)
    dtAV = torch.cat((rho.new_full((1,), huge), avPair)).amin()

    ax, ay = ax[real], ay[real]
    forceOverH = ((ax.square() + ay.square()).sqrt() / h[real]).amax()
    dtForce = torch.where(forceOverH > 0., forceOverH.reciprocal().sqrt(), _UNCONSTRAINED)
    return ND21Rates(ax, ay, bxRate, byRate, thermalRate, alphaRate, drho, dh, dtCourant, dtForce, dtAV)
