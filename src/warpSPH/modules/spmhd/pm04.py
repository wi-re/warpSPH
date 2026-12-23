"""Price & Monaghan (2004), Paper I, 1D shock-tube pair operator.

Positions are one-dimensional. Velocity and physical B have three components.
The symmetric kernel average uses the individual compact supports 2h_i, 2h_j
without the grad-h terms introduced in Paper II.
"""

import math
from typing import Any, NamedTuple

import torch
import warp as wp
from warp.types import vector

from warpSPHCore import (ExtraKind, ExtraSpec, KernelFunctions, OperationProperties,
                         OperatorSpec, OutputSpec, SPHContext, SupportScheme,
                         adjacencyData, domainData, getParticle, gridData,
                         kernelState, launchOperator, scalar_t)
from warpSPHCore.kernels.gradient import sphKernelGradient_ij
from warpSPHCore.kernels.kernel import sphKernel_, sphKernel_ij
from warpSPHCore.math.wp_distance import computeDistanceVec
from warpSPHCore.radiusSearch.grid_util import getIndexRange
from warpSPHCore.type_config import offset_t

from ...systems.pm04 import MU
from ..eos import idealGasEOS


_vec1 = vector(length=1, dtype=scalar_t)
_vec3 = vector(length=3, dtype=scalar_t)


@wp.func
def _pairSums(
    i: wp.int32, query: Any, reference: Any, domain: domainData,
    useAdjacency: wp.bool, adjacency: adjacencyData, grid: gridData, properties: kernelState,
    v: wp.array(dtype=_vec3), b: wp.array(dtype=_vec3),
    p: wp.array(dtype=scalar_t), u: wp.array(dtype=scalar_t),
    fast: wp.array(dtype=scalar_t), dissipation: wp.array(dtype=scalar_t),
    courantOnly: wp.bool,
):
    xi, si, mi, rhoi, ki = getParticle(query, i)
    zero = scalar_t(0.)
    one = scalar_t(1.)
    half = scalar_t(0.5)
    inverseMu = one / scalar_t(wp.static(MU))
    vi, bi = v[i], b[i]
    stressi = _vec3()
    inverseRhoiSquared = zero
    referenceWi = zero
    if not courantOnly:
        inverseRhoiSquared = one / (rhoi * rhoi)
        stressi = bi * (bi[0] * inverseMu)
        stressi[0] -= p[i] + half * wp.dot(bi, bi) * inverseMu
        stressi *= inverseRhoiSquared
        # Eq. (53) uses Δp/h=1/1.5. Core's argument is the radius 2h.
        referenceWi = sphKernel_(_vec1(si / scalar_t(3.)), si, properties.kernelFunction)

    drho = zero
    de = zero
    dTensile = zero
    dv = _vec3()
    db = _vec3()
    maxSignal = zero
    maxCourant = zero
    signalNeighbor = wp.int32(-1)
    courantNeighbor = wp.int32(-1)
    begin, count = getIndexRange(i, 0, useAdjacency, adjacency, grid, query, domain)
    for index in range(count):
        j = wp.int32(adjacency.neighborList[begin + offset_t(index)])
        xj, sj, mj, rhoj, kj = getParticle(reference, j)
        r = computeDistanceVec(xi, xj, domain)
        distance = wp.abs(r[0])
        if zero < distance and distance < wp.max(si, sj):
            vj = v[j]
            jumpV = vi - vj
            normal = r[0] / distance
            normalMotion = jumpV[0] * normal
            baseSignal = fast[i] + fast[j]
            # Eqs. (59)–(60). Keep §4.3’s switched β=1 for all comparisons.
            courantSignal = baseSignal + wp.abs(normalMotion)
            courant = courantSignal / (scalar_t(0.25) * (si + sj))
            if courant > maxCourant:
                maxCourant = courant
                courantNeighbor = j
            if not courantOnly:
                signal = baseSignal - normalMotion  # Eq. (46), as used in Eq. (49).
                if signal > maxSignal:
                    maxSignal = signal
                    signalNeighbor = j
                bj = b[j]
                inverseRhojSquared = one / (rhoj * rhoj)
                stressj = bj * (bj[0] * inverseMu)
                stressj[0] -= p[j] + half * wp.dot(bj, bj) * inverseMu
                stressj *= inverseRhojSquared
                gradient = sphKernelGradient_ij(r, si, sj, properties, domain)[0]
                weightedGradient = mj * gradient

                # Eqs. (15), (17), (19), (22).
                drho += weightedGradient * jumpV[0]
                dv += weightedGradient * (stressi + stressj)
                de += weightedGradient * (wp.dot(vi, stressj) + wp.dot(vj, stressi))
                db += (weightedGradient / rhoi) * (jumpV[0] * bi - bi[0] * jumpV)

                # Eqs. (52)–(54), only in the spatial direction in 1D.
                referenceWj = sphKernel_(_vec1(sj / scalar_t(3.)), sj, properties.kernelFunction)
                ratio = sphKernel_ij(r, si, sj, properties, domain) / (half * (referenceWi + referenceWj))
                ratioSquared = ratio * ratio
                correction = -scalar_t(0.4) * inverseMu * ratioSquared * ratioSquared * ratio
                tensile = weightedGradient * correction * (
                    bi[0] * bi[0] * inverseRhoiSquared + bj[0] * bj[0] * inverseRhojSquared)
                dv[0] += tensile
                dTensile += vi[0] * tensile

                # j points from b to a, so approach is negative. Eq. (60)
                # states the gate explicitly despite the sign typo in §7.1.4.
                if normalMotion < zero:
                    rhoMean = half * (rhoi + rhoj)
                    kMean = half * (dissipation[i] + dissipation[j])
                    radial = weightedGradient * normal
                    weight = kMean * signal * radial / rhoMean
                    jumpB = _vec3(zero, bi[1] - bj[1], bi[2] - bj[2])
                    # Along v_hat=jumpV/|jumpV|, the product in (68)–(70)
                    # is just jumpV, and the difference of squared projections
                    # in (71) is (vi+vj)·jumpV. Use the transverse magnetic
                    # energy of (35) paired with (40), which gives (37).
                    jumpEnergy = (half * wp.dot(vi + vj, jumpV) + u[i] - u[j]
                                  + half * inverseMu * wp.dot(bi + bj, jumpB) / rhoMean)
                    dv += weight * jumpV
                    de += weight * jumpEnergy
                    db += (rhoi * weight / rhoMean) * jumpB

    return drho, dv, db, de, dTensile, signalNeighbor, courantNeighbor


@wp.func
def _pairSignalsAt(
    i: wp.int32, j: wp.int32, xi: _vec1, reference: Any, domain: domainData,
    v: wp.array(dtype=_vec3), fast: wp.array(dtype=scalar_t),
):
    xj, sj, mj, rhoj, kj = getParticle(reference, j)
    r = computeDistanceVec(xi, xj, domain)[0]
    normalMotion = (v[i][0] - v[j][0]) * (r / wp.abs(r))
    return fast[i] + fast[j], normalMotion, sj


@wp.kernel
def _pairs(
    query: Any, reference: Any, domain: domainData,
    useAdjacency: wp.bool, adjacency: adjacencyData, grid: gridData,
    corrections: Any, properties: kernelState,
    v: wp.array(dtype=_vec3), b: wp.array(dtype=_vec3),
    p: wp.array(dtype=scalar_t), u: wp.array(dtype=scalar_t),
    fast: wp.array(dtype=scalar_t), dissipation: wp.array(dtype=scalar_t),
    courantOnly: wp.bool, switchScale: scalar_t, dissipationFloor: scalar_t,
    constantDissipation: wp.bool,
    densityRate: wp.array(dtype=scalar_t), acceleration: wp.array(dtype=_vec3),
    fieldRate: wp.array(dtype=_vec3), totalEnergyRate: wp.array(dtype=scalar_t),
    alphaRate: wp.array(dtype=scalar_t), maxSignalRate: wp.array(dtype=scalar_t),
    tensileWork: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    xi, si, mi, rhoi, ki = getParticle(query, i)

    # Warp's reverse replay needs the completed density sum for the
    # compression gate. Replay the helper as a call, outside its loop.
    drho, dv, db, de, dTensile, signalNeighbor, courantNeighbor = _pairSums(
        i, query, reference, domain, useAdjacency, adjacency, grid, properties,
        v, b, p, u, fast, dissipation, courantOnly)

    # Re-evaluate just each winning pair to differentiate its signal.
    # Reverse-mode Warp does not preserve the running maximum of a dynamic loop.
    zero = scalar_t(0.)
    maxCourant = zero
    if courantNeighbor >= 0:
        base, normalMotion, sj = _pairSignalsAt(i, courantNeighbor, xi, reference, domain, v, fast)
        maxCourant = (base + wp.abs(normalMotion)) / (scalar_t(0.25) * (si + sj))

    dk = zero
    if not courantOnly and not constantDissipation:
        source = switchScale * wp.max(drho / rhoi, zero)
        maxSignal = zero
        if signalNeighbor >= 0:
            base, normalMotion, sj = _pairSignalsAt(i, signalNeighbor, xi, reference, domain, v, fast)
            maxSignal = base - normalMotion
        decay = scalar_t(0.1) * maxSignal / (scalar_t(0.5) * si)
        dk = source - decay * (dissipation[i] - dissipationFloor)
    densityRate[i] = drho
    acceleration[i] = dv
    fieldRate[i] = db
    totalEnergyRate[i] = de + dTensile
    alphaRate[i] = dk
    maxSignalRate[i] = maxCourant
    tensileWork[i] = dTensile


_SPEC = OperatorSpec(
    kernel=_pairs,
    outputs=(OutputSpec(dtype=scalar_t), OutputSpec(dtype=_vec3), OutputSpec(dtype=_vec3),
             OutputSpec(dtype=scalar_t), OutputSpec(dtype=scalar_t), OutputSpec(dtype=scalar_t),
             OutputSpec(dtype=scalar_t)),
    extras=tuple(ExtraSpec(name, ExtraKind.TENSOR) for name in ('v', 'b', 'p', 'u', 'fast', 'dissipation'))
    + tuple(ExtraSpec(name, ExtraKind.SCALAR)
            for name in ('courantOnly', 'switchScale', 'dissipationFloor', 'constantDissipation')),
)


class PM04Pairs(NamedTuple):
    densityRate: torch.Tensor
    acceleration: torch.Tensor
    fieldRate: torch.Tensor
    totalEnergyRate: torch.Tensor
    alphaRate: torch.Tensor
    maxSignalRate: torch.Tensor


def pm04Pairs(state, config, adjacency, *, courantOnly=False, returnTensileWork=False):
    """Return Paper I spatial rates before any fixed-endpoint masking.

    With returnTensileWork, return (rates, specific tensile work rate) on device.
    The sum after multiplying by particle mass is Eq. (54)'s energy source.
    """
    if config.dim != 1 or config.kernel != KernelFunctions.CubicSpline:
        raise ValueError('The PM04 shock pair operator requires a 1D cubic spline')
    if adjacency is None:
        raise ValueError('The PM04 pair operator requires the current Core adjacency')
    rho, v, b = state.densities, state.velocities, state.magneticField
    alfvenSquared = b.square().sum(dim=1) / (MU * rho)
    thermal = state.specificTotalEnergies - 0.5 * (v.square().sum(dim=1) + alfvenSquared)
    gamma = state.gamma
    _, _, pressure, sound = idealGasEOS(None, thermal, None, rho, gamma)
    # Eq. (51) normalizes the source using the compression ratio at γ=5/3.
    switchScale = math.log(4.) / math.log((gamma + 1.) / (gamma - 1.))
    soundSquared = sound.square()
    transverseAlfvenSquared = b[:, 1:].square().sum(dim=1) / (MU * rho)
    # Algebraically identical to (47), with no cancellation when B is parallel.
    discriminant = (soundSquared - alfvenSquared).square() + 4 * soundSquared * transverseAlfvenSquared
    fast = (0.5 * (soundSquared + alfvenSquared + discriminant.sqrt())).sqrt()
    properties = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric)
    context = SPHContext(query=state, properties=properties, domain=config.domain,
                         adjacency=adjacency, reference=state)
    rates = launchOperator(_SPEC, context, v=v, b=b, p=pressure, u=thermal, fast=fast,
                           dissipation=state.dissipation, courantOnly=wp.bool(courantOnly),
                           switchScale=scalar_t(switchScale), dissipationFloor=scalar_t(state.dissipationFloor),
                           constantDissipation=wp.bool(state.constantDissipation))
    pairs = PM04Pairs(*rates[:6])
    if returnTensileWork:
        return pairs, rates[6]
    return pairs
