"""Fixed-support shock terms with positive pair heating.

Price & Monaghan (2005), eqs. 27, 34, 36 and 38, and Tricco & Price (2013),
eq. 6. The transverse resistivity option changes only the pair signal to
the relative transverse speed from Price et al. (2018), eq. 185. It retains
the local arithmetic-mean density weight and paired heating.
"""

from typing import Any, NamedTuple

import torch
import warp as wp
from warp.types import vector
from warpSPHCore import (
    ExtraKind, ExtraSpec, OperationProperties, OperatorSpec, OutputSpec,
    SPHContext, SupportScheme, adjacencyData, domainData, getParticle,
    gridData, kernelState, launchOperator, scalar_t,
)
from warpSPHCore.kernels.gradient import sphKernelGradient_ij
from warpSPHCore.math.wp_distance import computeDistanceVec
from warpSPHCore.radiusSearch.grid_util import getIndexRange
from warpSPHCore.type_config import offset_t


_vec1 = vector(length=1, dtype=scalar_t)
_vec2 = vector(length=2, dtype=scalar_t)
_vec3 = vector(length=3, dtype=scalar_t)
_approachFactor = 2.0


@wp.func
def _physicalDirection(direction: _vec1):
    return _vec3(direction[0], scalar_t(0.), scalar_t(0.))


@wp.func
def _physicalDirection(direction: _vec2):
    return _vec3(direction[0], direction[1], scalar_t(0.))


@wp.func
def _physicalDirection(direction: _vec3):
    return direction


@wp.kernel
def _dissipationKernel(
    query: Any, reference: Any, domain: domainData,
    useAdjacency: wp.bool, adjacency: adjacencyData, grid: gridData,
    corrections: Any, properties: kernelState,
    velocities: wp.array(dtype=_vec3), fieldOverDensity: wp.array(dtype=_vec3),
    speed: wp.array(dtype=scalar_t), alphaV: scalar_t, alphaB: scalar_t,
    inverseMu: scalar_t, transverseSignal: wp.bool, ratesOnly: wp.bool,
    acceleration: wp.array(dtype=_vec3), induction: wp.array(dtype=_vec3),
    viscousHeating: wp.array(dtype=scalar_t), resistiveHeating: wp.array(dtype=scalar_t),
    dampingRate: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    xi, hi, mi, rhoi, ki = getParticle(query, i)
    dv = _vec3()
    dq = _vec3()
    heatV = scalar_t(0.)
    heatB = scalar_t(0.)
    rateV = scalar_t(0.)
    rateB = scalar_t(0.)
    zero = scalar_t(0.)
    half = scalar_t(0.5)
    vi = velocities[i]
    bi = rhoi * fieldOverDensity[i]
    beta = scalar_t(wp.static(_approachFactor))
    begin, count = getIndexRange(i, 0, useAdjacency, adjacency, grid, query, domain)
    for index in range(count):
        j = wp.int32(adjacency.neighborList[begin + offset_t(index)])
        xj, hj, mj, rhoj, kj = getParticle(reference, j)
        r = computeDistanceVec(xi, xj, domain)
        radius = wp.max(hi, hj)
        distanceSquared = wp.dot(r, r)
        if zero < distanceSquared and distanceSquared < radius * radius:
            rhat = r / wp.sqrt(distanceSquared)
            gradient = sphKernelGradient_ij(r, hi, hj, properties, domain)
            # For a common-support cubic spline, -grad W dot rhat is nonnegative.
            rhoMean = half * (rhoi + rhoj)
            radialWeight = -mj * wp.dot(gradient, rhat) / rhoMean
            pairSpeed = half * (speed[i] + speed[j])
            if alphaV > zero:
                direction = _physicalDirection(rhat)
                approach = wp.max(-wp.dot(vi - velocities[j], direction), zero)
                viscosity = alphaV * radialWeight
                if ratesOnly:
                    # Derivative of (pairSpeed + beta * approach) * approach
                    # on the compressive side. Also bounds the separating side.
                    rateV += viscosity * (pairSpeed + scalar_t(2.) * beta * approach)
                else:
                    force = viscosity * (pairSpeed + beta * approach) * approach
                    dv += force * direction
                    heatV += half * force * approach
            if alphaB > zero:
                if transverseSignal:
                    # Zero for uniform translation and relative normal motion.
                    magneticSpeed = wp.length(wp.cross(vi - velocities[j], _physicalDirection(rhat)))
                else:
                    magneticSpeed = pairSpeed
                resistivity = alphaB * radialWeight * magneticSpeed / rhoMean
                if ratesOnly:
                    # B = rho q. Density is frozen for the diffusion bound.
                    rateB += rhoi * resistivity
                else:
                    jump = rhoj * fieldOverDensity[j] - bi
                    dq += resistivity * jump
                    heatB += half * inverseMu * resistivity * wp.dot(jump, jump)
    acceleration[i] = dv
    induction[i] = dq
    viscousHeating[i] = heatV
    resistiveHeating[i] = heatB
    # Each frozen spatial operator has spectral radius at most twice its
    # largest sum of pair rates (scalar or block Gershgorin bound).
    dampingRate[i] = scalar_t(2.) * wp.max(rateV, rateB)


_SPEC = OperatorSpec(
    kernel=_dissipationKernel,
    outputs=(OutputSpec(dtype=_vec3), OutputSpec(dtype=_vec3),
             OutputSpec(dtype=scalar_t), OutputSpec(dtype=scalar_t), OutputSpec(dtype=scalar_t)),
    extras=tuple(ExtraSpec(name, ExtraKind.TENSOR) for name in ('velocities', 'fieldOverDensity', 'speed'))
           + tuple(ExtraSpec(name, ExtraKind.SCALAR) for name in ('alphaV', 'alphaB', 'inverseMu', 'transverseSignal', 'ratesOnly')),
)


class Dissipation(NamedTuple):
    acceleration: torch.Tensor
    induction: torch.Tensor
    viscousHeating: torch.Tensor
    resistiveHeating: torch.Tensor


def _evaluate(state, config, model, adjacency, speed, *, ratesOnly):
    if adjacency is None:
        raise ValueError('SPMHD dissipation requires a current Verlet adjacency')
    properties = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric)
    context = SPHContext(query=state, properties=properties, domain=config.domain,
                         adjacency=adjacency, reference=state)
    return launchOperator(_SPEC, context, velocities=state.velocities,
                          fieldOverDensity=state.fieldOverDensity, speed=speed,
                          alphaV=scalar_t(model.alphaViscosity), alphaB=scalar_t(model.alphaResistivity),
                          inverseMu=scalar_t(1 / model.mu),
                          transverseSignal=wp.bool(model.resistivitySignal == 'transverse'),
                          ratesOnly=wp.bool(ratesOnly))


def shockDissipation(state, config, model, adjacency, speed):
    """Return dv/dt, d(B/rho)/dt and the two specific heating rates."""
    dv, dq, viscous, resistive, _ = _evaluate(state, config, model, adjacency, speed, ratesOnly=False)
    return Dissipation(dv, dq, viscous, resistive)


def shockDampingRate(state, config, model, adjacency, speed):
    """Per-particle damping bound with the stage's signal speeds held fixed."""
    return _evaluate(state, config, model, adjacency, speed, ratesOnly=True)[-1]
