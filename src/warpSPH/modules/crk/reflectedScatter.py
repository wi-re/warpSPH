"""Complete the 1D CRK scatter sums with actual reflected gas donors."""

import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec1
from warpSPHCore.crk.kernel import correctGradientCRK
from warpSPHCore.dataTypes.adjacency_t import adjacencyData
from warpSPHCore.kernels.gradient import sphGradient_
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.wp_type_config import offset_t, scalar_t

from .analytic import storeDensity
from .reflected import reflectedSeparation


_mat11 = wp.types.matrix(shape=(1, 1), dtype=scalar_t)


@wp.kernel(enable_backward=False)
def _complete_moments(
    rows: fb.InteractionRows1D, gas: adjacencyData, kernel: int,
    volumes: wp.array(dtype=scalar_t),
    m0: wp.array(dtype=scalar_t), m1: wp.array(dtype=scalar_t), m2: wp.array(dtype=scalar_t),
    d0: wp.array(dtype=scalar_t), d1: wp.array(dtype=scalar_t), d2: wp.array(dtype=scalar_t),
    num_neighbors: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    # Preparation searches every face at four times the incoming maximum H.
    # One Owen update and the shrink-only clamp keep all H_j in that envelope.
    if fb.interaction_count(rows, i) == 0:
        return
    i0, i1, i2 = scalar_t(m0[i]), scalar_t(m1[i]), scalar_t(m2[i])
    di0, di1, di2 = scalar_t(d0[i]), scalar_t(d1[i]), scalar_t(d2[i])
    count = wp.int32(num_neighbors[i])
    start = gas.neighborOffsets[i]
    for k in range(gas.numNeighbors[i]):
        j = int(gas.neighborList[start + offset_t(k)])
        support = rows.supports[j]
        volume = volumes[j]
        for face in range(rows.points.shape[0]):
            active, separation = reflectedSeparation(rows, i, j, face, support)
            if active:
                r = separation[0]
                weight = volume * sphKernel_(separation, support, kernel)
                derivative = volume * sphGradient_(separation, support, kernel)[0]
                # Differentiate at fixed source, also for the image of i itself.
                i0 += weight
                i1 += r * weight
                i2 += r * r * weight
                di0 += derivative
                di1 += weight + r * derivative
                di2 += r * (scalar_t(2.0) * weight + r * derivative)
                count += 1
    m0[i] = i0
    m1[i] = i1
    m2[i] = i2
    d0[i] = di0
    d1[i] = di1
    d2[i] = di2
    num_neighbors[i] = count


@wp.kernel(enable_backward=False)
def _complete_density(
    rows: fb.InteractionRows1D, gas: adjacencyData, kernel: int,
    masses: wp.array(dtype=scalar_t), volumes: wp.array(dtype=scalar_t),
    a: wp.array(dtype=scalar_t), b: wp.array(dtype=scalar_t),
    numerator: wp.array(dtype=scalar_t), denominator: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    if rows.status[0] != 0:
        return
    mass_sum, volume_sum = scalar_t(numerator[i]), scalar_t(denominator[i])
    if fb.interaction_count(rows, i) == 0:
        storeDensity(rows, i, mass_sum, volume_sum, numerator)
        return
    ai, bi = a[i], b[i]
    start = gas.neighborOffsets[i]
    for k in range(gas.numNeighbors[i]):
        j = int(gas.neighborList[start + offset_t(k)])
        support = rows.supports[j]
        volume = volumes[j]
        for face in range(rows.points.shape[0]):
            active, separation = reflectedSeparation(rows, i, j, face, support)
            if active:
                corrected_weight = ai * (scalar_t(1.0) + bi * separation[0]) * sphKernel_(separation, support, kernel)
                mass_sum += (masses[j] * volume) * corrected_weight
                volume_sum += (volume * volume) * corrected_weight
    storeDensity(rows, i, mass_sum, volume_sum, numerator)


@wp.kernel(enable_backward=False)
def _complete_velocity_gradient(
    rows: fb.InteractionRows1D, gas: adjacencyData, kernel: int,
    velocities: wp.array(dtype=scalar_t), body_velocities: wp.array2d(dtype=scalar_t),
    volumes: wp.array(dtype=scalar_t),
    a: wp.array(dtype=scalar_t), b: wp.array(dtype=scalar_t),
    da: wp.array(dtype=scalar_t), db: wp.array(dtype=scalar_t),
    gradient: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    if fb.interaction_count(rows, i) == 0:
        return
    total = scalar_t(gradient[i])
    velocity = velocities[i]
    ai, bi, dai, dbi = a[i], vec1(b[i]), vec1(da[i]), _mat11(db[i])
    start = gas.neighborOffsets[i]
    for k in range(gas.numNeighbors[i]):
        j = int(gas.neighborList[start + offset_t(k)])
        support = rows.supports[j]
        volume = volumes[j]
        for face in range(rows.points.shape[0]):
            active, separation = reflectedSeparation(rows, i, j, face, support)
            if active:
                weight = sphKernel_(separation, support, kernel)
                derivative = sphGradient_(separation, support, kernel)
                corrected = correctGradientCRK(weight, derivative, separation, ai, bi, dai, dbi, 1)
                wall_velocity = body_velocities[rows.body_rows[face], 0]
                # The image and query relative velocities in the wall frame.
                difference = (wall_velocity - velocities[j]) + (wall_velocity - velocity)
                total += difference * volume * corrected[0]
    if not wp.isfinite(total):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
    gradient[i] = total


def completeMoments(state, domain, kernel, continuation, volumes, moments, numNeighbors):
    _, gas, _, _ = continuation.gasViews
    continuation.evaluate(state, domain, _complete_moments, (gas, kernel.value, volumes),
                          (*[value.view(-1) for value in moments], numNeighbors))


def completeDensity(state, domain, kernel, volumes, crk, continuation, numerator, denominator):
    _, gas, _, _ = continuation.gasViews
    continuation.evaluate(state, domain, _complete_density,
                          (gas, kernel.value, state.masses, volumes, crk.A, crk.B.view(-1)),
                          (numerator, denominator))
    return numerator


def completeVelocityGradient(gradient, state, domain, kernel, volumes, crk, continuation):
    _, gas, _, _ = continuation.gasViews
    continuation.evaluate(state, domain, _complete_velocity_gradient,
                          (gas, kernel.value, state.velocities.view(-1), state.bodyVelocities, volumes,
                           crk.A, crk.B.view(-1), crk.gradA.view(-1), crk.gradB.view(-1)),
                          (gradient.view(-1),))
    return gradient
