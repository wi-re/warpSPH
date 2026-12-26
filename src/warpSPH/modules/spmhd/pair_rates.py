"""Particle pair laws for the NDSPMHD and Phantom rate gathers."""

from typing import Any

import warp as wp
from warp.types import vector

from warpSPHCore import safe_sqrt, scalar_t

from ..pressure.wp_perSidePressure import weightedPerSideGradient


vec3 = vector(length=3, dtype=scalar_t)


@wp.func
def physicalNormal(separation: Any, distance: scalar_t, dimension: int):
    # Keep the small spatial loop outside the CSR loop's adjoint replay.
    normal = vec3()
    for axis in range(dimension):
        normal[axis] = separation[axis] / distance
    return normal


@wp.func
def fastWaveSpeed(sound: scalar_t, wave2: scalar_t, fieldNormal: scalar_t, inverseRho: scalar_t):
    projectedSound = sound * fieldNormal
    discriminant = wave2 * wave2 - scalar_t(4.) * (projectedSound * projectedSound) * inverseRho
    return safe_sqrt(scalar_t(0.5) * (wave2 + safe_sqrt(wp.max(discriminant, scalar_t(0.)))))


@wp.func
def pairSignalSpeeds(fastSum: scalar_t, approach: scalar_t, beta: scalar_t):
    half = scalar_t(0.5)
    absoluteApproach = wp.abs(approach)
    viscosity = half * wp.max(fastSum - beta * approach, scalar_t(0.))
    resistivity = half * fastSum + absoluteApproach
    courant = wp.max(wp.max(viscosity, resistivity), half * (fastSum + beta * absoluteApproach))
    return viscosity, resistivity, courant


@wp.func
def negativeCleaningGradient(
    psiI: scalar_t, psiJ: scalar_t, massJ: scalar_t, normal: vec3,
    inverseSquareI: scalar_t, inverseSquareJ: scalar_t,
    gradientI: scalar_t, gradientJ: scalar_t,
):
    weight = weightedPerSideGradient(psiI * inverseSquareI, psiJ * inverseSquareJ, gradientI, gradientJ)
    return -(massJ * weight) * normal


@wp.func
def pressureAndMagneticForce(
    bi: vec3, bj: vec3, normal: vec3, massJ: scalar_t,
    biOverRho: vec3, bjOverRho: vec3, biNormal: scalar_t, bjNormal: scalar_t,
    gasOverRho2I: scalar_t, gasOverRho2J: scalar_t,
    fieldOverRho2I: scalar_t, fieldOverRho2J: scalar_t,
    inverseRhoI: scalar_t, inverseRhoJ: scalar_t,
    gradientI: scalar_t, gradientJ: scalar_t, gradientMean: scalar_t,
    symmetricDivergence: scalar_t, force: int, stressOffset: scalar_t,
):
    gasPressure = weightedPerSideGradient(gasOverRho2I, gasOverRho2J, gradientI, gradientJ)
    magneticPressure = scalar_t(0.5) * weightedPerSideGradient(fieldOverRho2I, fieldOverRho2J, gradientI, gradientJ)
    anisotropic = vec3()
    if force == 5:
        # Morris' anisotropic stress difference.
        inverseRhoProduct = inverseRhoI * inverseRhoJ
        anisotropic = gradientMean * (bj * bjNormal - bi * biNormal) * inverseRhoProduct
    elif force == 3:
        # NDSPMHD v2.1 cross-projects B on the opposite side of each gradient.
        inverseRhoProduct = inverseRhoI * inverseRhoJ
        anisotropic = (bi * (bjNormal * gradientI) + bj * (biNormal * gradientJ)) * inverseRhoProduct
    else:
        # Symmetric anisotropic stress, with the release's offset (2)
        # or the full B div(B) source correction (6).
        stressI = biOverRho * wp.dot(biOverRho, normal)
        stressJ = bjOverRho * wp.dot(bjOverRho, normal)
        if force == 2:
            # Subtract the isotropic offset along the full separation vector.
            correction = stressOffset * normal
            stressI -= correction * (inverseRhoI * inverseRhoI)
            stressJ -= correction * (inverseRhoJ * inverseRhoJ)
        anisotropic = stressI * gradientI + stressJ * gradientJ
    isotropic = -((massJ * gasPressure) * normal)
    magnetic = massJ * (anisotropic - magneticPressure * normal)
    if force == 6:
        magnetic -= (bi * massJ) * symmetricDivergence
    return isotropic, magnetic


@wp.func
def pairDissipation(
    jumpB: vec3, normal: vec3, massJ: scalar_t, rhoI: scalar_t,
    approach: scalar_t, projectedJumpV: scalar_t, jumpPressure: scalar_t, jumpThermal: scalar_t,
    viscousSpeed: scalar_t, magneticSpeed: scalar_t, inverseDensityMean: scalar_t, gradientMean: scalar_t,
    alpha: scalar_t, alphaU: scalar_t, alphaB: scalar_t, resistivityEnabled: wp.bool,
):
    half = scalar_t(0.5)
    heat = scalar_t(0.)
    acceleration = vec3()
    induction = vec3()
    if approach < scalar_t(0.):
        viscousWeight = viscousSpeed * inverseDensityMean * gradientMean
        viscosity = (alpha * viscousWeight) * (-approach)
        acceleration = -(massJ * viscosity) * normal
        heat = viscousWeight * ((-alpha * half) * (projectedJumpV * projectedJumpV))
    if alphaU != scalar_t(0.):
        thermalSpeed = safe_sqrt(wp.abs(jumpPressure) * inverseDensityMean)
        thermalWeight = thermalSpeed * inverseDensityMean * gradientMean
        heat += thermalWeight * (alphaU * jumpThermal)
    # The resistivity switch may start at zero but has a nonzero
    # directional derivative with respect to its coefficient there.
    if resistivityEnabled:
        magneticWeight = magneticSpeed * inverseDensityMean * gradientMean
        magneticHeat = (-alphaB * half) * wp.dot(jumpB, jumpB) * inverseDensityMean
        heat += magneticWeight * magneticHeat
        resistiveField = (alphaB * magneticWeight) * (jumpB * inverseDensityMean)
        induction = (rhoI * massJ) * resistiveField
    return acceleration, induction, massJ * heat


@wp.func
def ohmicPair(
    jumpB: vec3, massJ: scalar_t, inverseRhoI: scalar_t, inverseRhoJ: scalar_t,
    distance: scalar_t, gradientI: scalar_t, gradientMean: scalar_t, eta: scalar_t,
):
    # NDSPMHD v2.1 applies the Brookshaw Laplacian with the local gradient.
    # Its Joule heating uses the pair mean, which need not cancel magnetic
    # energy loss exactly when the corrected gradients differ.
    weight = (massJ * inverseRhoJ) * (eta / distance)
    induction = (scalar_t(2.) * weight * gradientI) * jumpB
    heat = -(weight * inverseRhoI * gradientMean) * wp.dot(jumpB, jumpB)
    return induction, heat


@wp.func
def phantomDissipation(
    jumpV: vec3, jumpB: vec3, normal: vec3, massJ: scalar_t,
    approach: scalar_t, jumpPressure: scalar_t, jumpThermal: scalar_t,
    waveI: scalar_t, waveJ: scalar_t, inverseRhoI: scalar_t, inverseRhoJ: scalar_t,
    rhoSum: scalar_t, gradientI: scalar_t, gradientJ: scalar_t,
    alphaI: scalar_t, alphaJ: scalar_t, alphaU: scalar_t, alphaB: scalar_t, beta: scalar_t,
):
    """Per-side viscosity, conductivity, and transverse-signal resistivity."""
    zero = scalar_t(0.)
    halfMassJ = scalar_t(0.5) * massJ
    scaledGradI = halfMassJ * inverseRhoI * gradientI
    scaledGradJ = halfMassJ * inverseRhoJ * gradientJ
    acceleration = vec3()
    heat = zero
    if approach < zero:
        viscousI = scaledGradI * wp.max(alphaI * waveI - beta * approach, zero)
        viscousJ = scaledGradJ * wp.max(alphaJ * waveJ - beta * approach, zero)
        acceleration = ((viscousI + viscousJ) * approach) * normal
        heat = -viscousI * (approach * approach)

    # The non-self-gravitating decks use the pressure jump for conductivity.
    thermalSpeed = safe_sqrt(wp.abs(jumpPressure) * (scalar_t(2.) / rhoSum))
    heat += (alphaU * (scaledGradI + scaledGradJ)) * thermalSpeed * jumpThermal

    # v_sig,B = |v_ij × n|; the release evaluates the transverse projection.
    transverse = jumpV - approach * normal
    resistiveSpeed = safe_sqrt(wp.dot(transverse, transverse))
    resistiveWeight = (alphaB * (scaledGradI * inverseRhoI + scaledGradJ * inverseRhoJ)) * resistiveSpeed
    heat -= (scalar_t(0.5) * wp.dot(jumpB, jumpB)) * resistiveWeight
    return acceleration, resistiveWeight * jumpB, heat


@wp.func
def phantomTensileFraction(pressure: scalar_t, bSquared: scalar_t):
    fraction = scalar_t(0.)
    if bSquared > scalar_t(0.):
        plasmaBeta = (scalar_t(2.) * pressure) / bSquared
        fraction = wp.clamp((scalar_t(10.) - plasmaBeta) * scalar_t(0.125), scalar_t(0.), scalar_t(1.))
    return fraction
