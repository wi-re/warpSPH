"""Rates of the NDSPMHD v2.1 Cartesian Alfvén and Orszag–Tang fixtures.

Two spatial components and three components of velocity and magnetic field.
The selected release decks use thermal energy, mass-density summation, and
the full B div(B) force correction of Price (2012), Eq. (129).
"""

import math
from typing import NamedTuple

import torch
from torch.nn.functional import pad


_MIN_SIGNAL = 1.e-10
_UNCONSTRAINED = 1.e6


class ND21Rates2D(NamedTuple):
    dv: torch.Tensor
    db: torch.Tensor
    den: torch.Tensor
    dalpha: torch.Tensor
    dpsi: torch.Tensor
    drho: torch.Tensor
    dh: torch.Tensor
    dtCourant: torch.Tensor
    dtForce: torch.Tensor
    dtAV: torch.Tensor
    divB: torch.Tensor
    gradPsi: torch.Tensor
    dtClean: torch.Tensor | None = None
    cleaningDivB: torch.Tensor | None = None
    cleaningEnergy: torch.Tensor | None = None
    cleaningDamping: torch.Tensor | None = None


class ND21Divergences2D(NamedTuple):
    release: torch.Tensor
    difference: torch.Tensor
    symmetric: torch.Tensor


def nd21Divergences2D(state, pairs, config):
    """Evaluate the three magnetic divergences on an accepted particle state.

    In sequence these are the release's mean-gradient difference diagnostic,
    the side-i difference of the constrained cleaning, and the symmetric
    force-6 estimate. All three have units of physical B per unit length.
    """
    i, j = pairs.i, pairs.j
    rho, massJ = state.rho, state.m[j]
    inverseRho = rho.reciprocal()
    inverseSquare = inverseRho.square()
    inverseOmega = state.omega.reciprocal()
    gradientI = pairs.gradWi * inverseOmega[i]
    gradientJ = pairs.gradWj * inverseOmega[j]
    gradientMean = 0.5 * (gradientI + gradientJ)
    normal = pairs.dx / pairs.distance[:, None]
    field = state.magneticField(config)[:, :2]
    bi, bj = field[i], field[j]
    projectedJump = ((bi - bj) * normal).sum(dim=1)
    projectionI = (bi * normal).sum(dim=1)
    projectionJ = (bj * normal).sum(dim=1)

    release = _differencePairDivergence(massJ, projectedJump, gradientMean)
    difference = _differencePairDivergence(massJ, projectedJump, gradientI)
    symmetric = massJ * _symmetricPairDivergence(
        projectionI, projectionJ, inverseSquare[i], inverseSquare[j], gradientI, gradientJ)
    sums = rho.new_zeros((len(rho), 3)).index_add(0, i, torch.stack((release, difference, symmetric), dim=1))
    nativeSum, differenceSum, symmetricSum = sums.unbind(dim=1)
    return ND21Divergences2D(nativeSum * inverseRho, differenceSum * inverseRho, symmetricSum * rho)


def nd21Rates2D(state, pairs, *, config, drho=None, dh=None):
    """Evaluate derivatives using directed, minimum-image density pairs.

    The induction derivative uses the native field variable of the deck.
    gradPsi is the separate negative cleaning gradient in the release. The
    selected leapfrog updates psi and leaves gradPsi out of the B update.
    The optional constrained cleaning instead evolves phi = psi/c_h and
    adds gradPsi to the native induction derivative.
    """
    if (config.imhd not in (1, 11) or config.imagforce != 6 or config.idivbzero not in (0, 2)
            or config.iav != 2 or config.iavlim not in (0, 2) or config.iavlimu or config.iavlimB):
        raise ValueError('Unsupported NDSPMHD 2D Alfvén/Orszag–Tang rate configuration')

    i, j = pairs.i, pairs.j
    normal2 = pairs.dx / pairs.distance[:, None]
    normal = pad(normal2, (0, 1))
    rho, h, mass = state.rho, state.h, state.m
    massJ = mass[j]
    inverseRho = rho.reciprocal()
    inverseSquare = inverseRho.square()
    inverseOmega = state.omega.reciprocal()
    gradientI = pairs.gradWi * inverseOmega[i]
    gradientJ = pairs.gradWj * inverseOmega[j]
    gradientMean = 0.5 * (gradientI + gradientJ)

    v, b, u = state.v, state.magneticField(config), state.en
    vi, vj, bi, bj = v[i], v[j], b[i], b[j]
    velocityJump = vi - vj
    fieldJump = bi - bj
    approach = (velocityJump[:, :2] * normal2).sum(dim=1)
    projectionBi = (bi[:, :2] * normal2).sum(dim=1)
    projectionBj = (bj[:, :2] * normal2).sum(dim=1)

    # Fast magnetosonic waves and release-specific dissipative signals.
    pressure = state.pressure(config)
    sound = (config.gamma * pressure / rho).sqrt()
    field2 = b.square().sum(dim=1)
    wave2 = sound.square() + field2 * inverseRho
    discriminantI = wave2[i].square() - 4 * (sound[i] * projectionBi).square() * inverseRho[i]
    discriminantJ = wave2[j].square() - 4 * (sound[j] * projectionBj).square() * inverseRho[j]
    fastI = (0.5 * (wave2[i] + discriminantI.sqrt())).sqrt()
    fastJ = (0.5 * (wave2[j] + discriminantJ.sqrt())).sqrt()
    fastSum = fastI + fastJ
    viscousSpeed = 0.5 * (fastSum - config.beta * approach).clamp_min(0.)
    magneticSpeed = 0.5 * fastSum + approach.abs()
    courantSpeed = torch.maximum(torch.maximum(viscousSpeed, magneticSpeed),
                                 0.5 * (fastSum + config.beta * approach.abs()))
    alphaPair = 0.5 * (state.alpha[i] + state.alpha[j])
    inverseDensityMean = 0.5 * (inverseRho[i] + inverseRho[j])

    # Pressure, magnetic stress and approach-gated artificial viscosity.
    viscousWeight = viscousSpeed * inverseDensityMean * gradientMean
    viscous = torch.where(approach < 0., (alphaPair * viscousWeight) * (-approach), 0.)
    pressureOverRho2 = pressure * inverseSquare
    gasPressure = pressureOverRho2[i] * gradientI + pressureOverRho2[j] * gradientJ
    fieldOverRho2 = field2 * inverseSquare
    magneticPressure = 0.5 * (fieldOverRho2[i] * gradientI + fieldOverRho2[j] * gradientJ)
    biOverRho = bi * inverseRho[i, None]
    bjOverRho = bj * inverseRho[j, None]
    projectionOverRhoI = (biOverRho[:, :2] * normal2).sum(dim=1)
    projectionOverRhoJ = (bjOverRho[:, :2] * normal2).sum(dim=1)
    stressI = (biOverRho * projectionOverRhoI[:, None]) * gradientI[:, None]
    stressJ = (bjOverRho * projectionOverRhoJ[:, None]) * gradientJ[:, None]
    accelerationPair = -((massJ * viscous)[:, None] * normal) - (massJ * gasPressure)[:, None] * normal
    accelerationPair += massJ[:, None] * ((stressI + stressJ) - magneticPressure[:, None] * normal)
    # The source correction uses the divergence in the symmetric stress,
    # which differs from the release's diagnostic divergence below.
    tensile = _symmetricPairDivergence(
        projectionBi, projectionBj, inverseSquare[i], inverseSquare[j], gradientI, gradientJ)
    accelerationPair -= (bi * massJ[:, None]) * tensile[:, None]

    # Thermal energy and induction with fixed artificial conduction and
    # resistivity. The Alfvén deck has both coefficients zero.
    projectedVelocityJump = (vi[:, :2] * normal2).sum(dim=1) - (vj[:, :2] * normal2).sum(dim=1)
    kineticHeat = torch.where(approach < 0., -alphaPair * 0.5 * projectedVelocityJump.square(), 0.)
    heat = viscousWeight * kineticHeat
    fieldPair = -(massJ[:, None] * (velocityJump * projectionOverRhoI[:, None])) * gradientI[:, None]
    if config.alphaUMin:
        thermalSpeed = ((pressure[i] - pressure[j]).abs() * inverseDensityMean).sqrt()
        thermalWeight = thermalSpeed * inverseDensityMean * gradientMean
        heat = heat + thermalWeight * (config.alphaUMin * (u[i] - u[j]))
    if config.alphaBMin:
        magneticWeight = magneticSpeed * inverseDensityMean * gradientMean
        magneticHeat = (-config.alphaBMin * 0.5) * fieldJump.square().sum(dim=1) * inverseDensityMean
        heat = heat + magneticWeight * magneticHeat
        resistiveField = (config.alphaBMin * magneticWeight)[:, None] * (fieldJump * inverseDensityMean[:, None])
        fieldPair = (rho[i] * massJ)[:, None] * resistiveField + fieldPair

    projectedFieldJump = (fieldJump[:, :2] * normal2).sum(dim=1)
    divergencePair = _differencePairDivergence(massJ, projectedFieldJump, gradientMean)
    accumulated = rho.new_zeros((len(rho), 8)).index_add(
        0, i, torch.cat((accelerationPair, fieldPair, (massJ * heat)[:, None], divergencePair[:, None]), dim=1))
    dv, baseInduction = accumulated[:, :3], accumulated[:, 3:6]
    heating, divB = accumulated[:, 6], accumulated[:, 7] * inverseRho

    if drho is None:
        densityNormal = pairs.dx / (pairs.distance + torch.finfo(rho.dtype).eps)[:, None]
        densityApproach = (velocityJump[:, :2] * densityNormal).sum(dim=1)
        rawDensity = massJ * densityApproach * pairs.gradWi
        drho = torch.zeros_like(rho).index_add(0, i, rawDensity) * inverseOmega
    if dh is None:
        dh = (-h / (2 * rho)) * drho

    if config.imhd == 11:
        db = baseInduction + (b * inverseRho[:, None]) * drho[:, None]
    else:
        db = baseInduction * inverseRho[:, None]
    den = heating + pressureOverRho2 * drho
    dalpha = torch.zeros_like(rho)
    if config.iavlim == 2:
        decay = config.avdecayconst * wave2.sqrt() / h
        compression = (drho * inverseRho).clamp_min(0.) * (2. - state.alpha)
        switchScale = math.log(4.) / math.log((config.gamma + 1.) / (config.gamma - 1.))
        dalpha = (config.alphaMin - state.alpha) * decay + switchScale * compression

    gradPsi = torch.zeros_like(b)
    dpsi = torch.zeros_like(rho)
    dtClean = cleaningDivB = cleaningEnergy = cleaningDamping = None
    if config.idivbzero == 2:
        cleaningSpeed = torch.cat((rho.new_zeros(1), courantSpeed)).amax()
        dpsi = -cleaningSpeed.square() * divB - ((config.psidecayfact * state.psi) * cleaningSpeed) / h
        gradPsi = _negativeGradient(state.psi, i, j, inverseSquare,
                                   gradientI, gradientJ, massJ, normal, gradPsi)
        psiScale = inverseRho if config.imhd == 11 else inverseSquare
        gradPsi = gradPsi * psiScale[:, None]
    elif config.cleanSigma is not None:
        # Tricco, Price & Bate (2016), Eqs. (14), (17), (18), (21).
        # The diagnostic divB above keeps the release's mean stencil.
        cleanSpeed = wave2.sqrt()
        phi = state.psi
        psi = cleanSpeed * phi
        diffDivergence = _differencePairDivergence(massJ, projectedFieldJump, gradientI)
        cleaningDivB = torch.zeros_like(rho).index_add(0, i, diffDivergence) * inverseRho
        damping = config.cleanSigma * cleanSpeed / h
        dpsi = -cleanSpeed * cleaningDivB + (0.5 * phi) * (drho * inverseRho) - damping * phi
        gradPsi = _negativeGradient(psi, i, j, inverseSquare,
                                   gradientI, gradientJ, massJ, normal, gradPsi)
        if config.imhd == 11:
            gradPsi = gradPsi * rho[:, None]
        db = db + gradPsi
        dtClean = (h / (cleanSpeed * max(1., config.cleanSigma))).amin()
        twiceEnergy = (mass * inverseRho) * phi.square()
        cleaningEnergy = 0.5 * twiceEnergy.sum()
        cleaningDamping = (twiceEnergy * damping).sum()

    inverseSignal = courantSpeed.reciprocal()
    courantPair = torch.minimum(h[i] * inverseSignal, h[j] * inverseSignal)
    courantPair = torch.where(courantSpeed > _MIN_SIGNAL, courantPair, _UNCONSTRAINED)
    dtCourant = torch.cat((rho.new_full((1,), _UNCONSTRAINED), courantPair)).amin()
    avSignal = alphaPair.clamp_min(max(config.alphaUMin, config.alphaBMin)) * viscousSpeed
    avPair = torch.minimum(h[i] / avSignal, h[j] / avSignal)
    huge = torch.finfo(rho.dtype).max
    avPair = torch.where(avSignal > _MIN_SIGNAL, avPair, huge)
    dtAV = torch.cat((rho.new_full((1,), huge), avPair)).amin()
    forceOverH = (dv.square().sum(dim=1).sqrt() / h).amax()
    dtForce = torch.where(forceOverH > 0., forceOverH.reciprocal().sqrt(), _UNCONSTRAINED)
    return ND21Rates2D(dv, db, den, dalpha, dpsi, drho, dh, dtCourant, dtForce, dtAV, divB, gradPsi,
                       dtClean, cleaningDivB, cleaningEnergy, cleaningDamping)


def _differencePairDivergence(mass, projectedJump, gradient):
    return -mass * projectedJump * gradient


def _symmetricPairDivergence(projectionI, projectionJ, inverseSquareI, inverseSquareJ, gradientI, gradientJ):
    return projectionI * inverseSquareI * gradientI + projectionJ * inverseSquareJ * gradientJ


def _negativeGradient(psi, i, j, inverseSquare, gradientI, gradientJ, massJ, normal, out):
    psiOverRho2 = psi * inverseSquare
    weight = psiOverRho2[i] * gradientI + psiOverRho2[j] * gradientJ
    contribution = -(massJ * weight)[:, None] * normal
    return out.index_add(0, i, contribution)
