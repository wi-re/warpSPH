"""Normal traction and mechanical power for compressible element walls."""

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.wp_type_config import offset_t, scalar_t

from ..crk.accel import computeCrkSPHAccelWarp
from ..crk.operators import _common
from ..pressure.elementWall import addPressureReaction
from .wall import _EPS, _fanBase, _fanRatio, _shockRoot, wallRiemannState


_vec1 = wp.types.vector(length=1, dtype=scalar_t)


@wp.func
def _face_normal(rows: fb.InteractionRows1D, face: int) -> scalar_t:
    return wp.sign(rows.points[face, 1][0] - rows.points[face, 0][0])


@wp.func
def _face_gap(rows: fb.InteractionRows1D, particle: int, face: int, normal: scalar_t) -> scalar_t:
    """Gas-side distance if this face is in the existing candidate row."""
    start = rows.csr.neighborOffsets[particle]
    for candidate in range(rows.csr.numNeighbors[particle]):
        if int(rows.csr.neighborList[start + offset_t(candidate)]) == face:
            hit = fb.element_interaction(rows, particle, candidate)
            return normal * (rows.points[face, 0][0] - hit.query[0])
    return scalar_t(wp.inf)


@wp.kernel(enable_backward=False)
def _project_face(
    rows: fb.InteractionRows1D,
    unit_force: wp.array(dtype=scalar_t),
    velocities: wp.array(dtype=scalar_t),
    body_velocities: wp.array2d(dtype=scalar_t),
    pressures: wp.array(dtype=scalar_t),
    densities: wp.array(dtype=scalar_t),
    face_radii: wp.array(dtype=scalar_t),
    kernel: int,
    demand_peak: wp.array(dtype=scalar_t),
    cutoff: wp.array(dtype=scalar_t),
    projected_sum: wp.array(dtype=scalar_t),
    face_pressure: wp.array(dtype=scalar_t),
    face_density: wp.array(dtype=scalar_t),
    face_approach: wp.array(dtype=scalar_t),
    face_normal: wp.array(dtype=scalar_t),
):
    face = wp.tid()
    demand_peak[face] = scalar_t(0)
    cutoff[face] = scalar_t(0)
    projected_sum[face] = scalar_t(0)
    face_pressure[face] = scalar_t(0)
    face_density[face] = scalar_t(0)
    face_approach[face] = scalar_t(0)
    face_normal[face] = scalar_t(0)
    if rows.status[0] != 0:
        return

    normal = _face_normal(rows, face)
    wall_velocity = body_velocities[rows.body_rows[face], 0]
    radius = face_radii[face]
    if not wp.isfinite(radius) or radius <= scalar_t(0):
        wp.atomic_or(rows.status, 0, fb.INVALID)
        return

    peak = scalar_t(-wp.inf)
    incidence = int(0)
    profile_sum = scalar_t(0)
    pressure_sum = scalar_t(0)
    density_sum = scalar_t(0)
    for i in range(rows.positions.shape[0]):
        gap = _face_gap(rows, i, face, normal)
        if gap >= scalar_t(0) and gap < rows.supports[i]:
            demand = normal * unit_force[i]
            if not wp.isfinite(demand):
                wp.atomic_or(rows.status, 0, fb.INVALID)
                return
            peak = wp.max(peak, demand)
            incidence += 1
        if gap >= scalar_t(0) and gap < radius:
            profile = sphKernel_(_vec1(gap), radius, kernel)
            profile_sum += profile
            pressure_sum += profile * pressures[i]
            density_sum += profile * densities[i]

    if (incidence == 0 or profile_sum <= scalar_t(0) or not wp.isfinite(profile_sum)
            or not wp.isfinite(pressure_sum) or not wp.isfinite(density_sum)
            or density_sum <= scalar_t(0)):
        wp.atomic_or(rows.status, 0, fb.INVALID)
        return

    # The centered maximum is zero. A threshold of -1 already gives
    # that donor unit weight, so the simplex threshold can only be higher.
    # Each update removes active donors or reaches the final active set.
    threshold = scalar_t(-1)
    previous_count = int(0)
    # At most incidence - 1 removals, one initial sum and one final
    # check. Keep the cutoff monotone even when a donor is within an
    # ulp of it, so a rounded-down mean cannot re-admit that donor.
    for iteration in range(incidence + 1):
        total = scalar_t(0)
        count = int(0)
        weight_total = scalar_t(0)
        approach_total = scalar_t(0)
        for i in range(rows.positions.shape[0]):
            gap = _face_gap(rows, i, face, normal)
            if gap >= scalar_t(0) and gap < rows.supports[i]:
                demand = normal * unit_force[i] - peak
                weight = demand - threshold
                if weight > scalar_t(0):
                    total += demand
                    count += 1
                    weight_total += weight
                    approach_total += weight * normal * (velocities[i] - wall_velocity)
        if count == 0 or not wp.isfinite(total):
            wp.atomic_or(rows.status, 0, fb.INVALID)
            return
        if count == previous_count:
            if (weight_total <= scalar_t(0) or not wp.isfinite(weight_total)
                    or not wp.isfinite(approach_total)):
                wp.atomic_or(rows.status, 0, fb.INVALID)
                return
            demand_peak[face] = peak
            cutoff[face] = threshold
            projected_sum[face] = weight_total
            face_pressure[face] = pressure_sum / profile_sum
            face_density[face] = density_sum / profile_sum
            face_approach[face] = approach_total / weight_total
            face_normal[face] = normal
            return
        threshold = wp.max(threshold, (total - scalar_t(1)) / scalar_t(count))
        previous_count = count
    wp.atomic_or(rows.status, 0, fb.INVALID)


@wp.kernel(enable_backward=False)
def _apply_traction(
    rows: fb.InteractionRows1D,
    unit_force: wp.array(dtype=scalar_t),
    masses: wp.array(dtype=scalar_t),
    velocities: wp.array(dtype=scalar_t),
    body_velocities: wp.array2d(dtype=scalar_t),
    demand_peak: wp.array(dtype=scalar_t),
    cutoff: wp.array(dtype=scalar_t),
    projected_sum: wp.array(dtype=scalar_t),
    star_pressure: wp.array(dtype=scalar_t),
    face_normal: wp.array(dtype=scalar_t),
    acceleration: wp.array(dtype=scalar_t),
    heating: wp.array(dtype=scalar_t),
    wall_power: wp.array(dtype=scalar_t),
):
    i = wp.tid()
    force = scalar_t(0)
    power = scalar_t(0)
    for candidate in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, candidate)
        face = int(hit.element)
        normal = face_normal[face]
        gap = normal * (rows.points[face, 0][0] - hit.query[0])
        if gap >= scalar_t(0) and gap < rows.supports[i]:
            weight = wp.max(scalar_t(0), (normal * unit_force[i] - demand_peak[face]) - cutoff[face])
            if not wp.isfinite(star_pressure[face]):
                wp.atomic_or(rows.status, 0, fb.INVALID)
            else:
                face_force = -normal * star_pressure[face] * (weight / projected_sum[face])
                force += face_force
                power += face_force * body_velocities[hit.body, 0]
    row_acceleration = force / masses[i]
    row_power = power / masses[i]
    acceleration[i] = row_acceleration
    heating[i] = row_power - velocities[i] * row_acceleration
    wall_power[i] = row_power


def crkUnitForce(state, config, schemeConfig, adjacency, stage, *, gradH=None):
    """The existing gas force operator supplies each row's constant unit-pressure
    response with zero pair velocity and zero reconstruction gradient.
    """
    arguments = _common(state, config, schemeConfig, adjacency, stage, gradH)
    arguments.update(queryPressures=torch.ones_like(state.pressures),
                     queryVelocities=torch.zeros_like(state.velocities),
                     queryVelocityTensor=torch.zeros_like(stage.velocityGradient))
    unit_acceleration, _, _ = computeCrkSPHAccelWarp(**arguments, retainPairs=False)
    return unit_acceleration[:, 0] * state.masses


def evaluateWallTraction(system, config, scheme, continuation, unitForce, *, density=None, volumes=None):
    """Apply physical pressure once and retain opposite loads on the stage bodies."""
    from ...rigidBody.loads import BodyLoadChannel, elementLoads, newStageLoads, reduceStageLoads
    state, boundary = system.state, system.boundaryAdjacency
    loads = newStageLoads(state)
    elements = elementLoads(loads, boundary, BodyLoadChannel.pressure, includeTorque=config.domain.dim == 2)
    if config.domain.dim == 2:
        acceleration, heat, power = evaluateSurfaceTraction(
            state, config, scheme, boundary, elements, density=density, volumes=volumes)
    else:
        acceleration, heat, reaction, power = _intervalTraction(state, config, scheme, continuation, unitForce, density)
        elements['intervals'][:, 0].copy_(reaction)
    reduceStageLoads(loads, state, boundary)
    return acceleration, heat, power, boundary, loads


def _intervalTraction(state, config, schemeConfig, continuation, unit_force, density):
    face_radii = continuation.radii
    demand_peak, cutoff, projected_sum, p, rho, approach, normal = (
        torch.empty_like(face_radii) for _ in range(7)
    )
    velocities = wp.from_torch(state.velocities.reshape(-1))
    body_velocities = wp.from_torch(state.bodyVelocities)
    force = wp.from_torch(unit_force)
    projection = tuple(wp.from_torch(t) for t in (demand_peak, cutoff, projected_sum))
    fb.evaluate(
        continuation.adjacencies, state.positions, state.supports, config.domain,
        operation={"intervals": _project_face}, status=continuation.status, by_element=True,
        inputs=(force, velocities, body_velocities, wp.from_torch(state.pressures),
                wp.from_torch(state.densities if density is None else density),
                wp.from_torch(face_radii), config.kernel.value),
        outputs=(*projection, *(wp.from_torch(t) for t in (p, rho, approach, normal))),
    )
    _, star_pressure = wallRiemannState(rho, p, approach, schemeConfig.gamma)

    acceleration = torch.empty_like(state.velocities)
    heating = torch.empty_like(state.internalEnergies)
    wall_power = torch.empty_like(state.internalEnergies)
    fb.evaluate(
        continuation.adjacencies, state.positions, state.supports, config.domain,
        operation={"intervals": _apply_traction}, status=continuation.status,
        inputs=(force, wp.from_torch(state.masses), velocities, body_velocities, *projection,
                wp.from_torch(star_pressure), wp.from_torch(normal)),
        outputs=(wp.from_torch(acceleration.reshape(-1)), wp.from_torch(heating), wp.from_torch(wall_power)),
    )
    reaction = torch.where(continuation.status == 0, normal * star_pressure, 0.0)
    return acceleration, heating, reaction, wall_power


_shock = wp.func(_shockRoot)
_fan_base = wp.func(_fanBase)
_fan_ratio = wp.func(_fanRatio)


@wp.func
def _incident_pressure(rho: scalar_t, pressure: scalar_t, approach: scalar_t, gamma: scalar_t):
    one = scalar_t(1)
    half = scalar_t(0.5)
    safe_rho = wp.max(rho, scalar_t(_EPS))
    p = wp.max(pressure, scalar_t(0))
    if approach >= scalar_t(0):
        return _shock(safe_rho, p, approach, gamma, one, half)
    c = wp.sqrt(gamma * wp.max(p, scalar_t(_EPS)) / safe_rho)
    base = wp.max(scalar_t(0), _fan_base(c, approach, gamma, one, half))
    return p * _fan_ratio(base, gamma, one)


@wp.kernel(enable_backward=False)
def _surface_traction(rows: fb.InteractionRows, kernel: wp.int32, gamma: scalar_t,
                      masses: wp.array(dtype=scalar_t), densities: wp.array(dtype=scalar_t),
                      volumes: wp.array(dtype=scalar_t),
                      pressures: wp.array(dtype=scalar_t), velocities: wp.array(dtype=vec2),
                      speeds: wp.array2d(dtype=scalar_t), acceleration: wp.array(dtype=vec2),
                      wall_power: wp.array(dtype=scalar_t), reactions: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    if rows.status[0] != 0 or fb.interaction_count(rows, i) == 0:
        return
    total = vec2(scalar_t(0))
    power = scalar_t(0)
    for k in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, k)
        if hit.active:
            # G points from the gas into the solid. Each edge gets its own
            # normal approach at a corner. The disc flux is radial.
            gradient = fb.kernel_gradient(rows, i, hit, kernel)
            norm = wp.length(gradient)
            if not wp.isfinite(norm):
                wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
                return
            if norm > scalar_t(0):
                speed = vec2(speeds[hit.body, 0], speeds[hit.body, 1])
                approach = wp.dot(velocities[i] - speed, gradient / norm)
                p = _incident_pressure(densities[i], pressures[i], approach, gamma)
                # The reflected half-kernel doubles the gas-side measure.
                # CRK supplies the same apparent area as its gas-pair force.
                if volumes:
                    rate = (scalar_t(2) * p * volumes[i] / masses[i]) * gradient
                else:
                    rate = (scalar_t(2) * p / densities[i]) * gradient
                if not wp.isfinite(rate[0]) or not wp.isfinite(rate[1]):
                    wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
                    return
                total -= rate
                power -= wp.dot(rate, speed)
                addPressureReaction(hit, masses[i] * rate, reactions)
    acceleration[i] = acceleration[i] + total
    wall_power[i] = wall_power[i] + power


def evaluateSurfaceTraction(state, config, scheme, boundary, elements, *, density=None, volumes=None):
    """Apply free-slip traction to the placed, nonrotating element walls."""
    acceleration = torch.zeros_like(state.velocities)
    power = torch.zeros_like(state.internalEnergies)
    rates = wp.from_torch(acceleration, dtype=vec2)
    work = wp.from_torch(power)
    inputs = (config.kernel.value, scalar_t(scheme.gamma), wp.from_torch(state.masses),
              wp.from_torch(state.densities if density is None else density),
              wp.from_torch(volumes) if volumes is not None else None, wp.from_torch(state.pressures),
              wp.from_torch(state.velocities, dtype=vec2), wp.from_torch(state.bodyVelocities))
    fb.evaluate(boundary.lists, state.positions, state.supports, config.domain,
                operation=dict.fromkeys(boundary.lists, _surface_traction), status=boundary.status[:1], inputs=inputs,
                outputs={kind: (rates, work, wp.from_torch(section)) for kind, section in elements.items()})
    return acceleration, power - (state.velocities * acceleration).sum(dim=-1), power
