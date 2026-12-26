"""Reflected gas moments and impermeable ALE wall flux for meshless gas."""

from dataclasses import replace
from typing import Any

import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.discs.contact import disc_surface_contact
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHBoundaries.fluxbridge.types.interactions import ElementInteraction, ElementInteraction1D
from warpSPHCore.dataTypes.adjacency_t import adjacencyData, gridData
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.math import matmul, zero_like_warp
from warpSPHCore.radiusSearch.grid_util import getIndexRange
from warpSPHCore.wp_type_config import offset_t, scalar_t

from ...rigidBody.elements import hasElementBodies
from ..compressibleWall.crkIncident import prepareCRKWalls
from ..compressibleWall.crkTraction import _face_normal, evaluateWallTraction
from ..crk.reflected import _imageVelocity, gasAdjacency, reflectedImageCount, reflectedImageGeometry, reflectedPair


def prepareMeshlessWalls(system, config):
    """Place and search the current element roster at the meshless support."""
    state = system.state
    if not hasElementBodies(state):
        return None
    return prepareCRKWalls(system, config, reflected=True, searchSupports=state.supports)


@wp.kernel(enable_backward=False)
def _complete_moments(
    rows: Any, kernel: int, depth: wp.array(dtype=scalar_t),
    use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
    omega: wp.array(dtype=scalar_t), moment: wp.array(dtype=Any), count: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if rows.status[0] != 0:
        return
    h = rows.supports[i]
    position = rows.positions[i]
    penetration = scalar_t(0)
    if wp.static(len(position) == 2):
        penetration = depth[0]
    total = scalar_t(0)
    second = zero_like_warp(moment[i])
    neighbors = int(0)
    for slot in range(reflectedImageCount(rows, i)):
        visit, geometry = reflectedImageGeometry(rows, i, slot, h, penetration)
        if not visit:
            continue
        for offset in range(num_offsets):
            begin, size = getIndexRange(i, offset, use_adjacency, adjacency, grid, rows, rows.domain)
            if begin < offset_t(0):
                continue
            for k in range(size):
                edge = begin + offset_t(k)
                j = int(adjacency.neighborList[edge] if use_adjacency else grid.sortIndex[edge])
                active, r, measure, _ = reflectedPair(rows, i, j, geometry, h, penetration)
                if active:
                    weight = measure * sphKernel_(r, h, kernel)
                    total += weight
                    second += weight * wp.outer(r, r)
                    if weight > scalar_t(0):
                        neighbors += 1
    omega[i] += total
    moment[i] += second
    count[i] += neighbors


def completeMeshlessMoments(state, config, continuation, omega, Ehat, cnt, adjacency):
    """Append image weights before Core forms volumes and inverts moments."""
    dim = config.domain.dim
    matrix_type = wp.types.matrix(shape=(dim, dim), dtype=scalar_t)
    continuation.evaluate(
        state, config.domain, dict.fromkeys(continuation.adjacencies, _complete_moments),
        (config.kernel.value, continuation.depth, *gasAdjacency(adjacency, config.domain)),
        (omega, wp.from_torch(Ehat, dtype=matrix_type), cnt),
    )


@wp.kernel(enable_backward=False)
def _complete_gradients(
    rows: Any, kernel: int, depth: wp.array(dtype=scalar_t),
    use_adjacency: bool, adjacency: adjacencyData, grid: gridData, num_offsets: int,
    density: wp.array(dtype=scalar_t), pressure: wp.array(dtype=scalar_t),
    velocity: wp.array2d(dtype=scalar_t), body_velocity: wp.array2d(dtype=scalar_t),
    inverse: wp.array3d(dtype=scalar_t), deficient: wp.array(dtype=wp.bool),
    density_gradient: wp.array(dtype=Any), velocity_gradient: wp.array(dtype=Any),
    pressure_gradient: wp.array(dtype=Any),
):
    i = wp.tid()
    if rows.status[0] != 0 or deficient[i]:
        return
    h = rows.supports[i]
    position = rows.positions[i]
    penetration = scalar_t(0)
    if wp.static(len(position) == 2):
        penetration = depth[0]
    delta_density = zero_like_warp(density_gradient[i])
    delta_pressure = zero_like_warp(pressure_gradient[i])
    delta_velocity = zero_like_warp(velocity_gradient[i])
    query_velocity = zero_like_warp(position)
    for component in range(wp.static(len(position))):
        query_velocity[component] = velocity[i, component]
    for slot in range(reflectedImageCount(rows, i)):
        visit, geometry = reflectedImageGeometry(rows, i, slot, h, penetration)
        if not visit:
            continue
        for offset in range(num_offsets):
            begin, size = getIndexRange(i, offset, use_adjacency, adjacency, grid, rows, rows.domain)
            if begin < offset_t(0):
                continue
            for k in range(size):
                edge = begin + offset_t(k)
                j = int(adjacency.neighborList[edge] if use_adjacency else grid.sortIndex[edge])
                active, r, measure, image = reflectedPair(rows, i, j, geometry, h, penetration)
                if active:
                    displacement = -r
                    weight = measure * sphKernel_(displacement, h, kernel)
                    if weight <= scalar_t(0):
                        continue
                    image_velocity = _imageVelocity(rows, geometry, image, j, velocity, body_velocity)
                    delta_density += weight * (density[j] - density[i]) * displacement
                    delta_pressure += weight * (pressure[j] - pressure[i]) * displacement
                    delta_velocity += weight * wp.outer(image_velocity - query_velocity, displacement)
    # Core can store the inverse with column-major inner strides.
    Ei = zero_like_warp(delta_velocity)
    for row in range(wp.static(len(position))):
        for column in range(wp.static(len(position))):
            Ei[row, column] = inverse[i, row, column]
    density_gradient[i] += matmul(Ei, delta_density)
    pressure_gradient[i] += matmul(Ei, delta_pressure)
    # Core stores the velocity component along the first axis, the derivative
    # direction along the second.
    velocity_gradient[i] += delta_velocity * Ei


def completeMeshlessGradients(geometry, continuation, density, velocity, pressure, bodyVelocity,
                              densityGradient, velocityGradient, pressureGradient):
    """Add reflected least-squares contributions to Core's existing gradients."""
    dim = geometry.dim
    vector_type = wp.types.vector(length=dim, dtype=scalar_t)
    matrix_type = wp.types.matrix(shape=(dim, dim), dtype=scalar_t)
    continuation.evaluate(
        geometry.particles, geometry.domain, dict.fromkeys(continuation.adjacencies, _complete_gradients),
        (geometry.kernel.value, continuation.depth, *gasAdjacency(geometry.adjacency, geometry.domain),
         density, pressure, velocity, bodyVelocity,
         geometry.Einv, wp.from_torch(geometry.deficient, dtype=wp.bool)),
        (wp.from_torch(densityGradient, dtype=vector_type), wp.from_torch(velocityGradient, dtype=matrix_type),
         wp.from_torch(pressureGradient, dtype=vector_type)),
    )


def meshlessWallUnitForce(ctx):
    """Return the 1D gas pressure force at P=1 and zero face mass flux."""
    if ctx.domain.dim != 1:
        return None
    # In a uniform, quiescent state each unprojected face carries A*P.
    area, _ = ctx.geom.residual()
    return -area[:, 0]


def meshlessWallRates(system, config, scheme, continuation, unitForce, *,
                      density, pressure, velocity, supports, internalEnergy):
    """Return the conserved momentum and energy rates and the reaction loads."""
    mass = system.state.Q[:, 0].contiguous()
    gas = replace(system.state, masses=mass, densities=density, pressures=pressure,
                  velocities=velocity, supports=supports, internalEnergies=internalEnergy)
    wall = replace(system, state=gas)
    acceleration, _, power, boundary, loads = evaluateWallTraction(
        wall, config, scheme, continuation, unitForce)
    # The wall face moves with the prescribed solid, so advective flux vanishes.
    return mass[:, None] * acceleration, mass * power, boundary, loads


@wp.func
def _wall_approach(rows: fb.InteractionRows1D, hit: ElementInteraction1D,
                   velocity: wp.array2d(dtype=scalar_t),
                   wall_velocity: wp.array2d(dtype=scalar_t), i: int) -> scalar_t:
    normal = _face_normal(rows, int(hit.element))
    return (velocity[i, 0] - wall_velocity[hit.body, 0]) * normal


@wp.func
def _wall_approach(rows: fb.InteractionRows, hit: ElementInteraction,
                   velocity: wp.array2d(dtype=scalar_t),
                   wall_velocity: wp.array2d(dtype=scalar_t), i: int) -> scalar_t:
    if rows.points.shape[1] == 1:
        _, outward = disc_surface_contact(hit.query, rows.points[hit.element, 0], rows.radii[hit.element])
    else:
        outward = fb.image_geometry(rows, hit, 0).normal
    relative = vec2(velocity[i, 0] - wall_velocity[hit.body, 0],
                    velocity[i, 1] - wall_velocity[hit.body, 1])
    return -wp.dot(relative, outward)


@wp.kernel(enable_backward=False)
def _limit_wall_dt(rows: Any, density: wp.array(dtype=scalar_t), pressure: wp.array(dtype=scalar_t),
                   velocity: wp.array2d(dtype=scalar_t), wall_velocity: wp.array2d(dtype=scalar_t),
                   gamma: scalar_t, cfl: scalar_t, dt: wp.array(dtype=scalar_t)):
    i = wp.tid()
    approach = scalar_t(0)
    for k in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, k)
        if hit.active:
            approach = wp.max(approach, _wall_approach(rows, hit, velocity, wall_velocity, i))
    if approach > scalar_t(0):
        # The specular state doubles the closing normal velocity in the
        # existing meshless signal c_i + c_j + closing speed.
        sound = wp.sqrt(gamma * pressure[i] / density[i])
        limit = cfl * rows.supports[i] / (sound + approach)
        dt[i] = wp.min(dt[i], limit)


def limitMeshlessWallTimestep(system, config, scheme, continuation, geometry, density, pressure, velocity, dt):
    """Restrict Core's support-length signal timestep using the moving wall."""
    continuation.evaluate(
        geometry.particles, config.domain, dict.fromkeys(continuation.adjacencies, _limit_wall_dt),
        (density, pressure, velocity, system.state.bodyVelocities, scalar_t(scheme.gamma), scalar_t(scheme.cfl)),
        (dt,),
    )
    return dt
