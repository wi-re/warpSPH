"""Graph-safe particle rates for the selected NDSPMHD v2.1 decks."""

import math
from typing import Any

import torch
import warp as wp

from warpSPHCore import adjacencyData, castTorchToWarpAsBuiltins, domainData, offset_t, safe_sqrt, scalar_t
from warpSPHCore.type_config import get_torch_precision

from ..eos._warp_ideal_gas import idealGasPressure, idealGasSoundSpeed
from ..pressure.wp_perSidePressure import weightedPerSideGradient
from ..reconstruction import rawPairVelocity

from .neighbors import KernelTable, kernelValueGradient, pairGeometry
from .pair_rates import (
    fastWaveSpeed, negativeCleaningGradient, pairDissipation, pairSignalSpeeds,
    physicalNormal, pressureAndMagneticForce, vec3,
)


wp.set_module_options({'fuse_fp': False})


@wp.struct
class RateParameters:
    gamma: scalar_t
    beta: scalar_t
    alphaMin: scalar_t
    alphaU: scalar_t
    alphaB: scalar_t
    decay: scalar_t
    compression: scalar_t
    thermalFloor: scalar_t
    fixedPeriodicGhosts: wp.bool
    conductivitySwitch: wp.bool
    resistivitySwitch: wp.bool
    nativeRatio: wp.bool
    force: int
    legacyCleaning: wp.bool
    constrainedCleaning: wp.bool
    sigma: scalar_t
    unconstrainedAV: scalar_t


@wp.func
def _physicalField(nativeField: vec3, rho: scalar_t, nativeRatio: wp.bool):
    field = nativeField
    if nativeRatio:
        field = nativeField * rho
    return field


@wp.func
def _physicalGradient(
    q2: scalar_t, inverseH: scalar_t, inverseOmega: scalar_t, dim: int, table: KernelTable,
):
    gradient = scalar_t(0.)
    if q2 < table.radiusSquared:
        _, radial = kernelValueGradient(q2, table)
        inverseVolume = inverseH
        if dim == 2:
            inverseVolume = inverseH * inverseH
        gradient = (radial * (inverseVolume * inverseH)) * inverseOmega
    return gradient


@wp.func
def _pairSums(
    i: int, positions: Any, kinds: wp.array(dtype=wp.int32),
    velocity: wp.array(dtype=vec3), field: wp.array(dtype=vec3),
    mass: wp.array(dtype=scalar_t), density: wp.array(dtype=scalar_t), smoothingLength: wp.array(dtype=scalar_t),
    omega: wp.array(dtype=scalar_t), thermal: wp.array(dtype=scalar_t), viscosity: wp.array(dtype=scalar_t),
    ghostViscosity: wp.array(dtype=scalar_t), conductivity: wp.array(dtype=scalar_t), resistivity: wp.array(dtype=scalar_t), cleaning: wp.array(dtype=scalar_t),
    neighbors: adjacencyData, domain: domainData, table: KernelTable, params: RateParameters,
    stressOffset: scalar_t,
):
    zero = scalar_t(0.)
    one = scalar_t(1.)
    half = scalar_t(0.5)
    vi = velocity[i]
    rhoi, hi = density[i], smoothingLength[i]
    inverseHi = one / hi
    inverseOmegaI = one / omega[i]
    inverseRhoI = one / rhoi
    inverseSquareI = inverseRhoI * inverseRhoI
    ui = thermal[i]
    bi = _physicalField(field[i], rhoi, params.nativeRatio)
    biOverRho = bi * inverseRhoI
    pressureI = idealGasPressure(rhoi, ui, params.gamma)
    soundI = idealGasSoundSpeed(rhoi, pressureI, params.gamma)
    field2I = wp.dot(bi, bi)
    wave2I = (soundI * soundI) + field2I * inverseRhoI
    psiI = cleaning[i]
    if params.constrainedCleaning:
        psiI = wp.sqrt(wave2I) * psiI
    alphaI = viscosity[i]
    alphaUI = params.alphaU
    if params.conductivitySwitch:
        alphaUI = conductivity[i]
    alphaBI = resistivity[i]
    resistivityEnabled = params.resistivitySwitch or params.alphaB != zero
    gasOverRho2I = pressureI * inverseSquareI
    fieldOverRho2I = field2I * inverseSquareI

    acceleration = vec3()
    induction = vec3()
    heating = zero
    thermalLaplacian = zero
    divergence = zero
    difference = zero
    symmetric = zero
    curl = vec3()
    cleaningGradient = vec3()
    courant = scalar_t(1.e6)
    av = params.unconstrainedAV
    signalMax = zero

    periodicAxis = domain.dim - 1
    halfPeriod = zero
    if params.fixedPeriodicGhosts:
        halfPeriod = half * (domain.domainMax[periodicAxis] - domain.domainMin[periodicAxis])
    start = neighbors.neighborOffsets[i]
    for k in range(neighbors.numNeighbors[i]):
        slot = neighbors.neighborList[start + offset_t(k)]
        j, separation, image = pairGeometry(positions, i, slot, domain)
        r2 = wp.dot(separation, separation)
        hj = smoothingLength[j]
        inverseHj = one / hj
        q2i = r2 * (inverseHi * inverseHi)
        q2j = r2 * (inverseHj * inverseHj)
        # CSR may include the skin and the two supports are independent.
        if r2 > zero and wp.min(q2i, q2j) < table.radiusSquared:
            d = wp.sqrt(r2)
            normal = physicalNormal(separation, d, domain.dim)
            vj = velocity[j]
            if image != 0:
                vj[0] = -vj[0]
            rhoj = density[j]
            inverseRhoJ = one / rhoj
            inverseSquareJ = inverseRhoJ * inverseRhoJ
            uiMinusUj = ui - thermal[j]
            pressureJ = idealGasPressure(rhoj, thermal[j], params.gamma)
            bj = _physicalField(field[j], rhoj, params.nativeRatio)
            bjOverRho = bj * inverseRhoJ
            soundJ = idealGasSoundSpeed(rhoj, pressureJ, params.gamma)
            field2J = wp.dot(bj, bj)
            wave2J = (soundJ * soundJ) + field2J * inverseRhoJ
            projectionI, projectionJ = wp.dot(bi, normal), wp.dot(bj, normal)
            jumpV, jumpB = rawPairVelocity(vi, vj), bi - bj
            approach = wp.dot(jumpV, normal)
            projectedJumpV = wp.dot(vi, normal) - wp.dot(vj, normal)
            projectedJumpB = wp.dot(jumpB, normal)
            fastSum = fastWaveSpeed(soundI, wave2I, projectionI, inverseRhoI) + fastWaveSpeed(
                soundJ, wave2J, projectionJ, inverseRhoJ)
            viscousSpeed, magneticSpeed, courantSpeed = pairSignalSpeeds(fastSum, approach, params.beta)
            gradI = _physicalGradient(q2i, inverseHi, inverseOmegaI, domain.dim, table)
            gradJ = _physicalGradient(q2j, inverseHj, one / omega[j], domain.dim, table)
            gradMean = half * (gradI + gradJ)
            inverseDensityMean = half * (inverseRhoI + inverseRhoJ)
            alphaJ = viscosity[j]
            if params.fixedPeriodicGhosts and kinds[j] != 0:
                if wp.abs(positions[i][periodicAxis] - positions[j][periodicAxis]) > halfPeriod:
                    alphaJ = ghostViscosity[j]
            alpha = half * (alphaI + alphaJ)
            alphaB = params.alphaB
            if params.resistivitySwitch:
                alphaB = half * (alphaBI + resistivity[j])
            massJ = mass[j]
            alphaU = params.alphaU
            if params.conductivitySwitch:
                alphaU = half * (alphaUI + conductivity[j])
                thermalLaplacian += (massJ * inverseRhoJ) * (uiMinusUj / d) * gradI
            viscousForce, dissipativeInduction, heat = pairDissipation(
                jumpB, normal, massJ, rhoi, approach, projectedJumpV, pressureI - pressureJ, uiMinusUj,
                viscousSpeed, magneticSpeed, inverseDensityMean, gradMean, alpha, alphaU, alphaB, resistivityEnabled)
            tensile = weightedPerSideGradient(
                projectionI * inverseSquareI, projectionJ * inverseSquareJ, gradI, gradJ)
            gasForce, magneticForce = pressureAndMagneticForce(
                bi, bj, normal, massJ, biOverRho, bjOverRho, projectionI, projectionJ,
                gasOverRho2I, pressureJ * inverseSquareJ, fieldOverRho2I, field2J * inverseSquareJ,
                inverseRhoI, inverseRhoJ, gradI, gradJ, gradMean, tensile, params.force, stressOffset)
            acceleration += (viscousForce + gasForce) + magneticForce
            idealInduction = -(massJ * (jumpV * wp.dot(biOverRho, normal))) * gradI
            induction += dissipativeInduction + idealInduction
            heating += heat
            divergence -= (massJ * projectedJumpB) * gradMean
            difference -= (massJ * projectedJumpB) * gradI
            symmetric += massJ * tensile
            if params.resistivitySwitch:
                curl += (massJ * wp.cross(jumpB, normal)) * gradMean
            if params.legacyCleaning or params.constrainedCleaning:
                psiJ = cleaning[j]
                if params.constrainedCleaning:
                    psiJ = wp.sqrt(wave2J) * psiJ
                cleaningGradient += negativeCleaningGradient(
                    psiI, psiJ, massJ, normal, inverseSquareI, inverseSquareJ, gradI, gradJ)
            if courantSpeed > scalar_t(1.e-10):
                inverseSignal = one / courantSpeed
                courant = wp.min(courant, wp.min(hi * inverseSignal, hj * inverseSignal))
            avSignal = wp.max(wp.max(alpha, alphaU), alphaB) * viscousSpeed
            if avSignal > scalar_t(1.e-10):
                av = wp.min(av, wp.min(hi / avSignal, hj / avSignal))
            signalMax = wp.max(signalMax, courantSpeed)

    return (acceleration, induction, heating, thermalLaplacian, divergence, difference, symmetric, curl, cleaningGradient,
            courant, av, signalMax, biOverRho, wave2I, gasOverRho2I)


@wp.kernel
def _resetReduction(reduction: wp.array(dtype=scalar_t), background: scalar_t):
    reduction[0] = scalar_t(0.)
    reduction[1] = background


@wp.kernel
def _maximumStress(
    field: wp.array(dtype=vec3), density: wp.array(dtype=scalar_t), thermal: wp.array(dtype=scalar_t),
    params: RateParameters, reduction: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    rho = density[i]
    b = _physicalField(field[i], rho, params.nativeRatio)
    stress = scalar_t(0.5) * wp.dot(b, b) - idealGasPressure(rho, thermal[i], params.gamma)
    wp.atomic_max(reduction, 1, stress)


@wp.kernel
def _gatherRates(
    positions: Any, kinds: wp.array(dtype=wp.int32),
    velocity: wp.array(dtype=vec3), field: wp.array(dtype=vec3), mass: wp.array(dtype=scalar_t),
    density: wp.array(dtype=scalar_t), smoothingLength: wp.array(dtype=scalar_t), omega: wp.array(dtype=scalar_t),
    thermal: wp.array(dtype=scalar_t), viscosity: wp.array(dtype=scalar_t),
    ghostViscosity: wp.array(dtype=scalar_t), conductivity: wp.array(dtype=scalar_t), resistivity: wp.array(dtype=scalar_t),
    cleaning: wp.array(dtype=scalar_t),
    neighbors: adjacencyData, domain: domainData, table: KernelTable, params: RateParameters,
    densityRate: wp.array(dtype=scalar_t), reduction: wp.array(dtype=scalar_t),
    positionRate: Any, velocityRate: wp.array(dtype=vec3), fieldRate: wp.array(dtype=vec3),
    thermalRate: wp.array(dtype=scalar_t), viscosityRate: wp.array(dtype=scalar_t),
    conductivityRate: wp.array(dtype=scalar_t),
    resistivityRate: wp.array(dtype=scalar_t), cleaningRate: wp.array(dtype=scalar_t),
    courantLimit: wp.array(dtype=scalar_t), forceLimit: wp.array(dtype=scalar_t),
    avLimit: wp.array(dtype=scalar_t), cleaningLimit: wp.array(dtype=scalar_t),
    releaseDivergence: wp.array(dtype=scalar_t), differenceDivergence: wp.array(dtype=scalar_t),
    symmetricDivergence: wp.array(dtype=scalar_t), cleaningGradient: wp.array(dtype=vec3),
    cleaningStoredEnergy: wp.array(dtype=scalar_t), cleaningDampedPower: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    zero = scalar_t(0.)
    one = scalar_t(1.)
    half = scalar_t(0.5)
    unbounded = scalar_t(1.e6)
    stressOffset = zero
    if params.force == 2:
        stressOffset = reduction[1]
    (dv, db, heating, thermalLaplacian, divergence, difference, symmetric, curl, gradPsi,
     dtCourant, dtAV, signalMax, biOverRho, wave2, gasOverRho2) = _pairSums(
        i, positions, kinds, velocity, field, mass, density, smoothingLength, omega, thermal, viscosity,
        ghostViscosity, conductivity, resistivity, cleaning, neighbors, domain, table, params, stressOffset)
    if params.legacyCleaning:
        wp.atomic_max(reduction, 0, signalMax)

    rho = density[i]
    inverseRho = one / rho
    h = smoothingLength[i]
    drho = densityRate[i]
    if params.nativeRatio:
        db = db * inverseRho
    else:
        db = db + biOverRho * drho
    du = heating + gasOverRho2 * drho
    divB = divergence * inverseRho
    diffDivB = difference * inverseRho
    cleanSpeed = wp.sqrt(wave2)
    decay = (params.decay * cleanSpeed) / h
    alpha = viscosity[i]
    compression = wp.max(drho * inverseRho, zero) * (scalar_t(2.) - alpha)
    dalpha = (params.alphaMin - alpha) * decay + params.compression * compression
    dalphaU = zero
    if params.conductivitySwitch:
        sourceU = zero
        if thermal[i] > params.thermalFloor:
            sourceU = (h * wp.abs(thermalLaplacian)) / wp.sqrt(thermal[i])
        dalphaU = (params.alphaU - conductivity[i]) * decay + sourceU
    dalphaB = zero
    if params.resistivitySwitch:
        current = curl * inverseRho
        sourceJ = safe_sqrt(wp.dot(current, current) * inverseRho)
        sourceDivB = scalar_t(10.) * wp.abs(divB) * wp.sqrt(inverseRho)
        alphaB = resistivity[i]
        dalphaB = (params.alphaB - alphaB) * decay + wp.max(sourceJ, sourceDivB) * (scalar_t(2.) - alphaB)

    dphi = zero
    dtClean = unbounded
    cleaningEnergy = zero
    cleaningDamping = zero
    if params.constrainedCleaning:
        phi = cleaning[i]
        damping = params.sigma * cleanSpeed / h
        dphi = -cleanSpeed * diffDivB + (half * phi) * (drho * inverseRho) - damping * phi
        if not params.nativeRatio:
            gradPsi = gradPsi * rho
        db = db + gradPsi
        dtClean = h / (cleanSpeed * wp.max(one, params.sigma))
        twiceCleaningEnergy = (mass[i] * inverseRho) * (phi * phi)
        cleaningEnergy = half * twiceCleaningEnergy
        cleaningDamping = twiceCleaningEnergy * damping
    elif params.legacyCleaning:
        psiScale = inverseRho
        if params.nativeRatio:
            psiScale = inverseRho * inverseRho
        gradPsi = gradPsi * psiScale

    dx = positions[i] * zero
    dtForce = unbounded
    if kinds[i] == 0:
        for axis in range(domain.dim):
            dx[axis] = velocity[i][axis]
        forceOverH = safe_sqrt(wp.dot(dv, dv)) / h
        if forceOverH > zero:
            dtForce = wp.sqrt(one / forceOverH)
    else:
        dv = vec3()
        db = vec3()
        du = zero
        dalpha = zero
        dalphaU = zero
        dalphaB = zero
        dphi = zero

    positionRate[i] = dx
    velocityRate[i] = dv
    fieldRate[i] = db
    thermalRate[i] = du
    viscosityRate[i] = dalpha
    if params.conductivitySwitch:
        conductivityRate[i] = dalphaU
    resistivityRate[i] = dalphaB
    cleaningRate[i] = dphi
    courantLimit[i] = dtCourant
    forceLimit[i] = dtForce
    avLimit[i] = dtAV
    cleaningLimit[i] = dtClean
    releaseDivergence[i] = divB
    differenceDivergence[i] = diffDivB
    symmetricDivergence[i] = symmetric * rho
    cleaningGradient[i] = gradPsi
    cleaningStoredEnergy[i] = cleaningEnergy
    cleaningDampedPower[i] = cleaningDamping


@wp.kernel
def _legacyCleaningRate(
    kinds: wp.array(dtype=wp.int32), reduction: wp.array(dtype=scalar_t), sigma: scalar_t,
    h: wp.array(dtype=scalar_t), psi: wp.array(dtype=scalar_t), divB: wp.array(dtype=scalar_t),
    dpsi: wp.array(dtype=scalar_t),
):
    """The native release advances psi but leaves its gradient out of induction."""
    i = wp.tid()
    value = scalar_t(0.)
    if kinds[i] == 0:
        speed = reduction[0]
        value = -(speed * speed) * divB[i] - ((sigma * psi[i]) * speed) / h[i]
    dpsi[i] = value


def _parameters(config):
    params = RateParameters()
    params.gamma = config.gamma
    params.beta = config.beta
    params.alphaMin = config.alphaMin
    params.alphaU = config.alphaUMin
    params.alphaB = config.alphaBMin
    params.decay = config.avdecayconst
    params.compression = math.log(4.) / math.log((config.gamma + 1.) / (config.gamma - 1.))
    params.thermalFloor = torch.finfo(get_torch_precision()).eps
    params.conductivitySwitch = config.iavlimu == 1
    params.resistivitySwitch = config.iavlimB == 2
    params.nativeRatio = config.imhd == 1
    params.force = config.imagforce
    params.legacyCleaning = config.idivbzero == 2
    params.constrainedCleaning = config.cleanSigma is not None
    params.sigma = config.psidecayfact if config.cleanSigma is None else config.cleanSigma
    params.unconstrainedAV = torch.finfo(get_torch_precision()).max
    return params


def launchRates(state, config, adjacency, out, *, rowCount=None, ghostViscosity=None):
    """Write a full derivative evaluation into graph-stable particle buffers.

    Density has already supplied drhodt and dhdt. Magnetic derivatives match
    the stored B or B/rho variable. Courant and force bounds are unscaled.
    """
    device = str(state.positions.device)
    stream = wp.get_stream(device) if state.positions.is_cuda else None
    count = state.positions.shape[0] if rowCount is None else rowCount
    view = castTorchToWarpAsBuiltins

    velocity, field = view(state.velocities), view(state.field)
    mass, rho, h = view(state.masses), view(state.densities), view(state.smoothingLengths)
    omega, thermal = view(state.omega), view(state.internalEnergies)
    alpha, alphaB, cleaning = view(state.viscosity), view(state.resistivity), view(state.cleaning)
    alphaU, dalphaU = (view(state.conductivity), view(out.dalphaUdt)) if config.iavlimu else (None, None)
    kinds = view(state.kinds)
    divB, dphi = view(out.divergence), view(out.dphidt)

    reduction = view(out.rateReduction)
    parameters = _parameters(config)
    parameters.fixedPeriodicGhosts = config.fixedX and ghostViscosity is not None
    ghostAlpha = view(ghostViscosity) if parameters.fixedPeriodicGhosts else alpha
    if config.imagforce == 2 or config.idivbzero == 2:
        wp.launch(_resetReduction, dim=1, inputs=[reduction, scalar_t(config.backgroundBx)],
                  device=device, stream=stream)
    if config.imagforce == 2:
        wp.launch(_maximumStress, dim=count, inputs=[field, rho, thermal, parameters, reduction],
                  device=device, stream=stream)
    wp.launch(_gatherRates, dim=count,
              inputs=[view(state.positions), kinds, velocity, field, mass, rho, h, omega, thermal, alpha,
                      ghostAlpha, alphaU, alphaB, cleaning, adjacency.adjacency, adjacency.domain, adjacency.table, parameters,
                      view(out.drhodt), reduction, view(out.dxdt), view(out.dvdt), view(out.dbdt),
                      view(out.dudt), view(out.dalphadt), dalphaU, view(out.dalphaBdt), dphi, view(out.dtCourant),
                      view(out.dtForce), view(out.dtAV), view(out.dtClean), divB, view(out.cleaningDivergence),
                      view(out.symmetricDivergence), view(out.cleaningGradient), view(out.cleaningEnergy),
                      view(out.cleaningDamping)],
              device=device, stream=stream)
    if config.idivbzero == 2:
        wp.launch(_legacyCleaningRate, dim=count,
                  inputs=[kinds, reduction, scalar_t(config.psidecayfact), h, cleaning, divB, dphi], device=device, stream=stream)
