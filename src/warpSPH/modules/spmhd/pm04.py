"""Price & Monaghan (2004), Paper I, 1D shock-tube pair operator.

Positions are one-dimensional. Velocity and physical B have three components.
The symmetric kernel average uses the individual compact supports 2h_i, 2h_j
without the grad-h terms introduced in Paper II.
"""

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

from ...systems.pm04 import GAMMA, K_MIN, MU
from ..eos import idealGasEOS


_vec1 = vector(length=1, dtype=scalar_t)
_vec3 = vector(length=3, dtype=scalar_t)
_switchScale = 1.2618595071429148  # log(4) / log(3), Eq. (51) at gamma=2


@wp.kernel
def _pairs(
    query: Any, reference: Any, domain: domainData,
    useAdjacency: wp.bool, adjacency: adjacencyData, grid: gridData,
    corrections: Any, properties: kernelState,
    v: wp.array(dtype=_vec3), b: wp.array(dtype=_vec3),
    p: wp.array(dtype=scalar_t), u: wp.array(dtype=scalar_t),
    fast: wp.array(dtype=scalar_t), dissipation: wp.array(dtype=scalar_t),
    courantOnly: wp.bool,
    densityRate: wp.array(dtype=scalar_t), acceleration: wp.array(dtype=_vec3),
    fieldRate: wp.array(dtype=_vec3), totalEnergyRate: wp.array(dtype=scalar_t),
    alphaRate: wp.array(dtype=scalar_t), maxSignalRate: wp.array(dtype=scalar_t),
    tensileWork: wp.array(dtype=scalar_t),
):
    i = wp.tid()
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
            # Eqs. (59)–(60). Fig. 2 uses the switch, for which §4.3 gives β=1.
            courantSignal = baseSignal + wp.abs(normalMotion)
            maxCourant = wp.max(maxCourant, courantSignal / (scalar_t(0.25) * (si + sj)))
            if not courantOnly:
                signal = baseSignal - normalMotion  # Eq. (46), as used in Eq. (49).
                maxSignal = wp.max(maxSignal, signal)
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

    dk = zero
    if not courantOnly:
        source = scalar_t(wp.static(_switchScale)) * wp.max(drho / rhoi, zero)
        decay = scalar_t(0.1) * maxSignal / (half * si)
        dk = source - decay * (dissipation[i] - scalar_t(wp.static(K_MIN)))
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
    + (ExtraSpec('courantOnly', ExtraKind.SCALAR),),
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
    _, _, pressure, sound = idealGasEOS(None, thermal, None, rho, GAMMA)
    soundSquared = sound.square()
    transverseAlfvenSquared = b[:, 1:].square().sum(dim=1) / (MU * rho)
    # Algebraically identical to (47), with no cancellation when B is parallel.
    discriminant = (soundSquared - alfvenSquared).square() + 4 * soundSquared * transverseAlfvenSquared
    fast = (0.5 * (soundSquared + alfvenSquared + discriminant.sqrt())).sqrt()
    properties = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric)
    context = SPHContext(query=state, properties=properties, domain=config.domain,
                         adjacency=adjacency, reference=state)
    rates = launchOperator(_SPEC, context, v=v, b=b, p=pressure, u=thermal, fast=fast,
                           dissipation=state.dissipation, courantOnly=wp.bool(courantOnly))
    pairs = PM04Pairs(*rates[:6])
    if returnTensileWork:
        return pairs, rates[6]
    return pairs
