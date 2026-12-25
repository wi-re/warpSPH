"""Pair laws shared by the 1.5D and 2.5D NDSPMHD v2.1 rate gathers."""

from typing import Any

import warp as wp
from warp.types import vector

from warpSPHCore import safe_sqrt, scalar_t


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
def symmetricDivergenceWeight(
    biNormal: scalar_t, bjNormal: scalar_t,
    inverseSquareI: scalar_t, inverseSquareJ: scalar_t,
    gradientI: scalar_t, gradientJ: scalar_t,
):
    return biNormal * inverseSquareI * gradientI + bjNormal * inverseSquareJ * gradientJ


@wp.func
def negativeCleaningGradient(
    psiI: scalar_t, psiJ: scalar_t, massJ: scalar_t, normal: vec3,
    inverseSquareI: scalar_t, inverseSquareJ: scalar_t,
    gradientI: scalar_t, gradientJ: scalar_t,
):
    weight = symmetricDivergenceWeight(psiI, psiJ, inverseSquareI, inverseSquareJ, gradientI, gradientJ)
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
    gasPressure = gasOverRho2I * gradientI + gasOverRho2J * gradientJ
    magneticPressure = scalar_t(0.5) * (fieldOverRho2I * gradientI + fieldOverRho2J * gradientJ)
    anisotropic = vec3()
    if force == 5:
        # Morris' anisotropic stress difference.
        inverseRhoProduct = inverseRhoI * inverseRhoJ
        anisotropic = gradientMean * (bj * bjNormal - bi * biNormal) * inverseRhoProduct
    else:
        # Symmetric anisotropic stress, with the release's offset (2)
        # or the full B div(B) source correction (6).
        stressI = biOverRho * wp.dot(biOverRho, normal)
        stressJ = bjOverRho * wp.dot(bjOverRho, normal)
        if force == 2:
            stressI[0] -= (stressOffset * normal[0]) * (inverseRhoI * inverseRhoI)
            stressJ[0] -= (stressOffset * normal[0]) * (inverseRhoJ * inverseRhoJ)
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
