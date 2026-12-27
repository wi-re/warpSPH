"""Complete CRK scatter sums with actual reflected gas donors."""

import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec1, vec2
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.crk.kernel import correctGradientCRK
from warpSPHCore.dataTypes.adjacency_t import adjacencyData
from warpSPHCore.kernels.gradient import sphGradient_
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.math.wp_delta import kroneckerDelta
from warpSPHCore.wp_type_config import offset_t, scalar_t

from .analytic import storeDensity
from .reflected import reflectedDisplacement, reflectedSeparation, slipVelocity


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
        storeDensity(rows.status, i, mass_sum, volume_sum, numerator)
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
    storeDensity(rows.status, i, mass_sum, volume_sum, numerator)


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
    if domain.dim == 1:
        continuation.evaluate(state, domain, _complete_moments, (gas, kernel.value, volumes),
                              (*[value.view(-1) for value in moments], numNeighbors))
    else:
        m0, m1, m2, d0, d1, d2 = moments
        outputs = (
            m0, wp.from_torch(m1, dtype=vec2), wp.from_torch(m2, dtype=mat22),
            wp.from_torch(d0, dtype=vec2), wp.from_torch(d1, dtype=mat22),
            wp.from_torch(d2.view(-1, 8), dtype=_vec8), numNeighbors,
        )
        continuation.evaluate(state, domain, {"discs": _complete_moments_2d, "polygons": _complete_moments_2d},
                              (gas, kernel.value, volumes, continuation.depth), outputs)


def completeDensity(state, domain, kernel, volumes, crk, continuation, numerator, denominator):
    _, gas, _, _ = continuation.gasViews
    if domain.dim == 1:
        continuation.evaluate(state, domain, _complete_density,
                              (gas, kernel.value, state.masses, volumes, crk.A, crk.B.view(-1)),
                              (numerator, denominator))
    else:
        continuation.evaluate(state, domain,
                              {"discs": _accumulate_density_2d, "polygons": _accumulate_density_2d},
                              (gas, kernel.value, state.masses, volumes, crk.A, wp.from_torch(crk.B, dtype=vec2),
                               continuation.depth),
                              (numerator, denominator))
        device = wp.device_from_torch(state.positions.device)
        with torchWarpStream(device):
            wp.launch(_finish_density, numerator.shape[0],
                      inputs=[wp.from_torch(continuation.status), wp.from_torch(numerator), wp.from_torch(denominator)],
                      device=device)
    return numerator


def completeVelocityGradient(gradient, state, domain, kernel, volumes, crk, continuation):
    _, gas, _, _ = continuation.gasViews
    if domain.dim == 1:
        continuation.evaluate(state, domain, _complete_velocity_gradient,
                              (gas, kernel.value, state.velocities.view(-1), state.bodyVelocities, volumes,
                               crk.A, crk.B.view(-1), crk.gradA.view(-1), crk.gradB.view(-1)),
                              (gradient.view(-1),))
    else:
        inputs = (
            gas, kernel.value, wp.from_torch(state.velocities, dtype=vec2), state.bodyVelocities, volumes,
            crk.A, wp.from_torch(crk.B, dtype=vec2), wp.from_torch(crk.gradA, dtype=vec2),
            wp.from_torch(crk.gradB, dtype=mat22), continuation.depth,
        )
        # CRK stores Core's component-by-derivative result as a transposed view.
        continuation.evaluate(state, domain,
                              {"discs": _complete_velocity_gradient_2d, "polygons": _complete_velocity_gradient_2d},
                              inputs, (wp.from_torch(gradient.mT, dtype=mat22),))
    return gradient


@wp.func
def scatterReach(rows: fb.InteractionRows, gas: adjacencyData, i: int, candidates: int,
                 penetration: scalar_t) -> scalar_t:
    if candidates == 0 or (candidates == 1 and fb.image_count(rows) == 1):
        return scalar_t(wp.inf)
    # If the largest live donor support misses this map, every donor misses.
    # Use the same signed-contact margin as the individual donor test.
    maximum_support = scalar_t(0)
    start = gas.neighborOffsets[i]
    for k in range(gas.numNeighbors[i]):
        j = int(gas.neighborList[start + offset_t(k)])
        maximum_support = wp.max(maximum_support, rows.supports[j])
    return maximum_support + penetration


_vec8 = wp.types.vector(length=8, dtype=scalar_t)


@wp.kernel(enable_backward=False)
def _complete_moments_2d(
    rows: fb.InteractionRows, gas: adjacencyData, kernel: int,
    volumes: wp.array(dtype=scalar_t), depth: wp.array(dtype=scalar_t),
    m0: wp.array(dtype=scalar_t), m1: wp.array(dtype=vec2), m2: wp.array(dtype=mat22),
    d0: wp.array(dtype=vec2), d1: wp.array(dtype=mat22), d2: wp.array(dtype=_vec8),
    num_neighbors: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    candidates = fb.interaction_count(rows, i)
    if candidates == 0:
        return
    i0, i1, i2 = scalar_t(m0[i]), vec2(m1[i]), mat22(m2[i])
    di0, di1, di2 = vec2(d0[i]), mat22(d1[i]), _vec8(d2[i])
    count = wp.int32(num_neighbors[i])
    penetration = depth[0]
    reach = scatterReach(rows, gas, i, candidates, penetration)
    start = gas.neighborOffsets[i]
    for neighbor in range(candidates):
        hit = fb.element_interaction(rows, i, neighbor)
        for image_index in range(fb.image_count(rows)):
            geometry = fb.image_geometry(rows, hit, image_index)
            if not geometry.active or geometry.distance >= reach:
                continue
            for k in range(gas.numNeighbors[i]):
                j = int(gas.neighborList[start + offset_t(k)])
                support = rows.supports[j]
                if geometry.distance >= support + penetration:
                    continue
                active, r, image = reflectedDisplacement(geometry, rows, j, support)
                if not active:
                    continue
                volume = image.jacobian * volumes[j]
                weight = volume * sphKernel_(r, support, kernel)
                derivative = volume * sphGradient_(r, support, kernel)
                rr = wp.outer(r, r)
                i0 += weight
                i1 += weight * r
                i2 += weight * rr
                di0 += derivative
                # Core stores the differentiation axis first. Hold the image
                # fixed, including when the donor is also the query.
                di1 += wp.outer(derivative, r) + weight * wp.identity(n=2, dtype=scalar_t)
                for g in range(2):
                    for a in range(2):
                        for b in range(2):
                            di2[g * 4 + a * 2 + b] += derivative[g] * rr[a, b] + weight * (
                                kroneckerDelta(g, a) * r[b] + kroneckerDelta(g, b) * r[a])
                count += 1
    m0[i] = i0
    m1[i] = i1
    m2[i] = i2
    d0[i] = di0
    d1[i] = di1
    d2[i] = di2
    num_neighbors[i] = count


@wp.kernel(enable_backward=False)
def _accumulate_density_2d(
    rows: fb.InteractionRows, gas: adjacencyData, kernel: int,
    masses: wp.array(dtype=scalar_t), volumes: wp.array(dtype=scalar_t),
    a: wp.array(dtype=scalar_t), b: wp.array(dtype=vec2), depth: wp.array(dtype=scalar_t),
    numerator: wp.array(dtype=scalar_t), denominator: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    candidates = fb.interaction_count(rows, i)
    if candidates == 0:
        return
    mass_sum, volume_sum = scalar_t(numerator[i]), scalar_t(denominator[i])
    ai, bi = a[i], b[i]
    penetration = depth[0]
    reach = scatterReach(rows, gas, i, candidates, penetration)
    start = gas.neighborOffsets[i]
    for neighbor in range(candidates):
        hit = fb.element_interaction(rows, i, neighbor)
        for image_index in range(fb.image_count(rows)):
            geometry = fb.image_geometry(rows, hit, image_index)
            if not geometry.active or geometry.distance >= reach:
                continue
            for k in range(gas.numNeighbors[i]):
                j = int(gas.neighborList[start + offset_t(k)])
                support = rows.supports[j]
                if geometry.distance >= support + penetration:
                    continue
                active, r, image = reflectedDisplacement(geometry, rows, j, support)
                if not active:
                    continue
                corrected = ai * (scalar_t(1) + wp.dot(bi, r)) * sphKernel_(r, support, kernel)
                measure = (image.jacobian * volumes[j]) * corrected
                mass_sum += masses[j] * measure
                volume_sum += volumes[j] * measure
    numerator[i] = mass_sum
    denominator[i] = volume_sum


@wp.kernel(enable_backward=False)
def _finish_density(status: wp.array(dtype=wp.int32), numerator: wp.array(dtype=scalar_t),
                    denominator: wp.array(dtype=scalar_t)):
    i = wp.tid()
    if status[0] == 0:
        storeDensity(status, i, numerator[i], denominator[i], numerator)


@wp.kernel(enable_backward=False)
def _complete_velocity_gradient_2d(
    rows: fb.InteractionRows, gas: adjacencyData, kernel: int,
    velocities: wp.array(dtype=vec2), body_velocities: wp.array2d(dtype=scalar_t),
    volumes: wp.array(dtype=scalar_t), a: wp.array(dtype=scalar_t), b: wp.array(dtype=vec2),
    da: wp.array(dtype=vec2), db: wp.array(dtype=mat22), depth: wp.array(dtype=scalar_t),
    gradient: wp.array(dtype=mat22),
):
    i = wp.tid()
    candidates = fb.interaction_count(rows, i)
    if candidates == 0:
        return
    total = mat22(gradient[i])
    velocity = velocities[i]
    ai, bi, dai, dbi = a[i], b[i], da[i], db[i]
    penetration = depth[0]
    reach = scatterReach(rows, gas, i, candidates, penetration)
    start = gas.neighborOffsets[i]
    for neighbor in range(candidates):
        hit = fb.element_interaction(rows, i, neighbor)
        body = hit.body
        wall_velocity = vec2(body_velocities[body, 0], body_velocities[body, 1])
        for image_index in range(fb.image_count(rows)):
            geometry = fb.image_geometry(rows, hit, image_index)
            if not geometry.active or geometry.distance >= reach:
                continue
            for k in range(gas.numNeighbors[i]):
                j = int(gas.neighborList[start + offset_t(k)])
                support = rows.supports[j]
                if geometry.distance >= support + penetration:
                    continue
                active, r, image = reflectedDisplacement(geometry, rows, j, support)
                if not active:
                    continue
                weight = sphKernel_(r, support, kernel)
                derivative = sphGradient_(r, support, kernel)
                corrected = correctGradientCRK(weight, derivative, r, ai, bi, dai, dbi, 2)
                relative = velocities[j] - wall_velocity
                reflected = slipVelocity(relative, image.normal, image.second_normal)
                difference = (wall_velocity - velocity) + reflected
                total += wp.outer((image.jacobian * volumes[j]) * difference, corrected)
    if not (wp.isfinite(total[0, 0]) and wp.isfinite(total[0, 1])
            and wp.isfinite(total[1, 0]) and wp.isfinite(total[1, 1])):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
    gradient[i] = total
