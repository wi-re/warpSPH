"""Consume the stage's frozen solid continuation in CRK particle sums."""

from dataclasses import dataclass

import torch
import warp as wp
from warpSPHCore import OperationProperties, SupportScheme, WarpOperation, scalar_t, warpOperation
from warpSPHBoundaries import fluxbridge as fb


@dataclass(frozen=True)
class CRKContinuation:
    adjacencies: dict
    status: object
    radii: object
    number: torch.Tensor | None
    mass: torch.Tensor | None
    velocity: torch.Tensor | None
    gasViews: tuple | None = None
    depth: torch.Tensor | None = None

    @property
    def reflected(self):
        return self.number is None

    def evaluate(self, state, domain, kernel, inputs=(), outputs=()):
        operation = kernel if isinstance(kernel, dict) else {"intervals": kernel}
        fb.evaluate(self.adjacencies, state.positions, state.supports, domain,
                    operation=operation, status=self.status,
                    inputs=[wp.from_torch(value) if isinstance(value, torch.Tensor) else value for value in inputs],
                    outputs=[wp.from_torch(value) if isinstance(value, torch.Tensor) else value
                             for value in outputs])


@wp.kernel
def _complete_owen(rows: fb.InteractionRows1D, number: wp.array(dtype=scalar_t),
                   value: wp.array(dtype=scalar_t), gradient: wp.array(dtype=scalar_t)):
    i = wp.tid()
    h = rows.supports[i]
    psi = scalar_t(value[i])
    psi_h = scalar_t(gradient[i])
    for neighbor in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, neighbor)
        if hit.active:
            occupancy, integral_norm = fb.interval_support_integrals(rows, hit, h)
            count = number[int(hit.element)]
            psi += count * h * occupancy
            psi_h += count * h * h * integral_norm
    value[i] = psi
    gradient[i] = psi_h


def completeOwen(state, domain, continuation, value, gradient):
    continuation.evaluate(state, domain, _complete_owen, (continuation.number,), (value, gradient))


@wp.kernel
def _complete_gather(rows: fb.InteractionRows1D, number: wp.array(dtype=scalar_t),
                     mass: wp.array(dtype=scalar_t), mass_weighted: bool,
                     result: wp.array(dtype=scalar_t)):
    i = wp.tid()
    total = scalar_t(result[i])
    for neighbor in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, neighbor)
        if hit.active:
            b = int(hit.element)
            weight = scalar_t(number[b])
            if mass_weighted:
                weight *= mass[b]
            total += weight * fb.interval_occupancy(rows, hit, rows.supports[i])
    result[i] = total


def completeGather(state, domain, continuation, result, *, mass_weighted=False):
    continuation.evaluate(state, domain, _complete_gather,
                          (continuation.number, continuation.mass, mass_weighted),
                          (result,))
    return result


def completedVolumes(state, domain, kernel, adjacency, continuation):
    unit = state.supports.new_ones(state.supports.shape)
    props = OperationProperties(kernel=kernel, operation=WarpOperation.Interpolate, supportMode=SupportScheme.Gather)
    count = warpOperation(state, props, domain=domain, adjacency=adjacency, queryValues=unit, queryVolumes=unit)
    if continuation.reflected:
        from .reflected import completeReflectedGather
        return completeReflectedGather(state, domain, kernel, continuation, count).reciprocal_()
    return completeGather(state, domain, continuation, count).reciprocal_()


@wp.kernel
def _complete_moments(rows: fb.InteractionRows1D, radii: wp.array(dtype=scalar_t),
                      m0: wp.array(dtype=scalar_t), m1: wp.array(dtype=scalar_t), m2: wp.array(dtype=scalar_t),
                      d0: wp.array(dtype=scalar_t), d1: wp.array(dtype=scalar_t), d2: wp.array(dtype=scalar_t)):
    i = wp.tid()
    i0 = scalar_t(m0[i])
    i1 = scalar_t(m1[i])
    i2 = scalar_t(m2[i])
    di0 = scalar_t(d0[i])
    di1 = scalar_t(d1[i])
    di2 = scalar_t(d2[i])
    for neighbor in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, neighbor)
        terms = fb.interval_moments(rows, hit, radii[int(hit.element)])
        i0 += terms.I0
        i1 += terms.I1
        i2 += terms.I2
        di0 += terms.D0
        di1 += terms.D1
        di2 += terms.D2
    m0[i] = i0
    m1[i] = i1
    m2[i] = i2
    d0[i] = di0
    d1[i] = di1
    d2[i] = di2


def completeMoments(state, domain, kernel, continuation, volumes, moments, numNeighbors):
    if continuation.reflected:
        from . import reflectedScatter
        return reflectedScatter.completeMoments(state, domain, kernel, continuation,
                                               volumes, moments, numNeighbors)
    continuation.evaluate(state, domain, _complete_moments, (continuation.radii,),
                          [value.view(-1) for value in moments])


@wp.func
def storeDensity(status: wp.array(dtype=wp.int32), i: int, mass_sum: scalar_t, volume_sum: scalar_t,
                 numerator: wp.array(dtype=scalar_t)):
    if not (wp.isfinite(mass_sum) and wp.isfinite(volume_sum)
            and mass_sum > scalar_t(0.0) and volume_sum > scalar_t(0.0)):
        wp.atomic_or(status, 0, wp.static(fb.INVALID))
        return
    density = mass_sum / volume_sum
    if not wp.isfinite(density):
        wp.atomic_or(status, 0, wp.static(fb.INVALID))
    numerator[i] = density


@wp.kernel
def _complete_density(rows: fb.InteractionRows1D,
                      radii: wp.array(dtype=scalar_t), number: wp.array(dtype=scalar_t),
                      mass: wp.array(dtype=scalar_t), a: wp.array(dtype=scalar_t), b: wp.array(dtype=scalar_t),
                      numerator: wp.array(dtype=scalar_t), denominator: wp.array(dtype=scalar_t)):
    i = wp.tid()
    mass_sum = scalar_t(numerator[i])
    volume_sum = scalar_t(denominator[i])
    for neighbor in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, neighbor)
        element = int(hit.element)
        terms = fb.interval_moments(rows, hit, radii[element])
        if terms.I0 > scalar_t(0.0):
            count = number[element]
            if count <= scalar_t(0.0) or not wp.isfinite(count):
                wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
                continue
            corrected = a[i] * (terms.I0 + b[i] * terms.I1)
            mass_sum += mass[element] * corrected
            volume_sum += corrected / count
    storeDensity(rows.status, i, mass_sum, volume_sum, numerator)


def completedDensity(state, domain, kernel, adjacency, volumes, crk, continuation):
    scatter = OperationProperties(kernel=kernel, operation=WarpOperation.Interpolate, supportMode=SupportScheme.Scatter)
    numerator = warpOperation(state, scatter, domain=domain, adjacency=adjacency,
                              queryValues=state.masses, queryVolumes=volumes, crkState=crk)
    denominator = warpOperation(state, scatter, domain=domain, adjacency=adjacency,
                                queryValues=volumes, queryVolumes=volumes, crkState=crk)
    if continuation.reflected:
        from . import reflectedScatter
        return reflectedScatter.completeDensity(state, domain, kernel, volumes, crk,
                                               continuation, numerator, denominator)
    continuation.evaluate(state, domain, _complete_density,
                          (continuation.radii, continuation.number, continuation.mass, crk.A, crk.B.flatten()),
                          (numerator, denominator))
    return numerator


@wp.kernel
def _complete_velocity_gradient(rows: fb.InteractionRows1D, radii: wp.array(dtype=scalar_t),
                                solid_velocity: wp.array(dtype=scalar_t), velocity: wp.array(dtype=scalar_t),
                                a: wp.array(dtype=scalar_t), b: wp.array(dtype=scalar_t),
                                da: wp.array(dtype=scalar_t), db: wp.array(dtype=scalar_t),
                                gradient: wp.array(dtype=scalar_t)):
    i = wp.tid()
    result = scalar_t(gradient[i])
    for neighbor in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, neighbor)
        element = int(hit.element)
        terms = fb.interval_moments(rows, hit, radii[element])
        corrected_gradient = da[i] * (terms.I0 + b[i] * terms.I1) + a[i] * (
            db[i] * terms.I1 + terms.D0 + b[i] * terms.D1)
        result += (solid_velocity[element] - velocity[i]) * corrected_gradient
    if not wp.isfinite(result):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
    gradient[i] = result


def completeVelocityGradient(gradient, state, domain, kernel, volumes, crk, continuation):
    if continuation.reflected:
        from . import reflectedScatter
        return reflectedScatter.completeVelocityGradient(gradient, state, domain, kernel,
                                                        volumes, crk, continuation)
    continuation.evaluate(state, domain, _complete_velocity_gradient,
                          (continuation.radii, continuation.velocity, state.velocities.flatten(),
                           crk.A, crk.B.flatten(), crk.gradA.flatten(), crk.gradB.flatten()),
                          (gradient.flatten(),))
    return gradient
