"""No-slip mirror viscosity and its reaction for non-particle wall elements."""

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec2
from warpSPHCore.kernels.properties import sphKernel_xi
from warpSPHCore.wp_type_config import scalar_t

from ...configurations.region import BCType
from ...enumTypes import ViscosityTerm
from ...rigidBody.loads import BodyLoadChannel, elementLoads
from ...rigidBody.transformation import rigidVelocityAtOffset
from ...utils.syncFree import deviceConstant


@wp.kernel(enable_backward=False)
def _viscosityWall(
    rows: fb.InteractionRows,
    kinds: wp.array(dtype=wp.int32),
    velocities: wp.array(dtype=vec2),
    densities: wp.array(dtype=scalar_t),
    masses: wp.array(dtype=scalar_t),
    bodyVelocities: wp.array2d(dtype=scalar_t),
    kernel: wp.int32,
    restDensity: scalar_t,
    viscosity: scalar_t,
    morris: bool,
    soundSpeed: scalar_t,
    acceleration: wp.array(dtype=vec2),
    forces: wp.array2d(dtype=scalar_t),
):
    particle = wp.tid()
    candidates = fb.interaction_count(rows, particle)
    if candidates == 0 or kinds[particle] != 0:
        return
    scale = -scalar_t(4) * viscosity
    if not morris:
        scale = -(restDensity * viscosity * soundSpeed) * rows.supports[particle] / (
            scalar_t(4) * sphKernel_xi(kernel, 2) * densities[particle])
    total = vec2(scalar_t(0))
    for candidate in range(candidates):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            wall = rigidVelocityAtOffset(bodyVelocities, int(hit.body), hit.query - hit.centre)
            weight = scalar_t(0)
            if morris:
                weight = fb.morris_weight(rows, particle, hit, kernel)
            else:
                weight = fb.kernel_laplacian(rows, particle, hit, kernel)
            term = (scale * weight) * (velocities[particle] - wall)
            total += term
            if forces.shape[0] != 0:
                force = -masses[particle] * term
                wp.atomic_add(forces, int(hit.element), 0, force[0])
                wp.atomic_add(forces, int(hit.element), 1, force[1])
    acceleration[particle] += total


def _viscosityLaw(diffusion):
    if diffusion.inviscid:
        return fb.Term.kernel_laplacian, diffusion.inviscidAlpha
    if diffusion.viscidNu != 0 and diffusion.viscousTerm != ViscosityTerm.morris1997:
        raise NotImplementedError(f"Physical viscosity has no element wall evaluator for {diffusion.viscousTerm.name}")
    return fb.Term.morris_weight, diffusion.viscidNu


def requireViscosityWall(state, config, schemeConfig):
    """Declare the wall term selected by the current fluid viscosity law."""
    term, viscosity = _viscosityLaw(schemeConfig.diffusionParams)
    if viscosity == 0:
        return
    for body in state.rigidBodies:
        if body.discretization is not None and body.kind not in (BCType.constant, BCType.noSlip):
            raise NotImplementedError(f"No element mirror-viscosity closure for {body.kind.name}")
    fb.require_terms(state.rigidBodies, (term,), config.kernel, config.domain)


def viscosityWallAcceleration(boundary, state, config, schemeConfig, stageLoads=None):
    """Mirror acceleration and element reaction for the selected fluid viscosity.

    Each element contributes -2 rho_0 nu_alpha L_0 (v_i - u_b(x_i)) / rho_i,
    for artificial viscosity, with nu_alpha = alpha c h_i / (8 xi). Morris
    contributes -4 nu I_0[K_1] (v_i - u_b(x_i)). Element loads contain the two
    force components. Distributed torque needs the first spatial moment of the selected weight.
    """
    term, viscosity = _viscosityLaw(schemeConfig.diffusionParams)
    if viscosity == 0:
        return None

    acceleration = state.velocities.new_zeros(state.velocities.shape)
    if stageLoads is not None:
        sections = elementLoads(stageLoads, boundary, BodyLoadChannel.viscous, includeTorque=False)
        forces = {kind: wp.from_torch(values) for kind, values in sections.items()}
    else:
        empty = wp.empty((0, 2), dtype=scalar_t, device=str(state.positions.device))
        forces = dict.fromkeys(boundary.lists, empty)
    fluid = schemeConfig.fluid
    result = wp.from_torch(acceleration, dtype=vec2)
    boundary.evaluate(dict.fromkeys(boundary.lists, _viscosityWall), state.positions,
                      state.supports, config.domain,
                      inputs=(wp.from_torch(state.kinds), wp.from_torch(state.velocities, dtype=vec2),
                              wp.from_torch(state.densities), wp.from_torch(state.masses),
                              wp.from_torch(state.bodyVelocities), int(config.kernel.value),
                              scalar_t(fluid.restDensity), scalar_t(viscosity), term == fb.Term.morris_weight,
                              scalar_t(fluid.fixedSoundSpeed)),
                      outputs={kind: (result, section) for kind, section in forces.items()})
    return acceleration


@wp.kernel(enable_backward=False)
def _affineViscosityWall(
    rows: fb.InteractionRows,
    kinds: wp.array(dtype=wp.int32),
    velocities: wp.array(dtype=vec2),
    jacobians: wp.array(dtype=mat22),
    densities: wp.array(dtype=scalar_t),
    masses: wp.array(dtype=scalar_t),
    bodyVelocities: wp.array2d(dtype=scalar_t),
    slip: wp.array(dtype=wp.int32),
    kernel: wp.int32,
    coefficient: scalar_t,
    projected: bool,
    acceleration: wp.array(dtype=vec2),
    forces: wp.array2d(dtype=scalar_t),
):
    particle = wp.tid()
    if kinds[particle] != 0:
        return
    count = fb.interaction_count(rows, particle)
    if count == 0:
        return
    scale = coefficient * rows.supports[particle] / (sphKernel_xi(kernel, 2) * densities[particle])
    if not projected:
        scale /= scalar_t(8)
    total = vec2(scalar_t(0))
    candidate = int(0)
    while candidate < count:
        contact = fb.body_surface_contact(rows, particle, candidate)
        if contact.active:
            body = int(contact.body)
            normal = contact.normal
            normalPart = wp.outer(normal, normal)
            offset = contact.gap * normal
            bodyVelocity = rigidVelocityAtOffset(bodyVelocities, body, contact.lever + offset)
            omega = bodyVelocities[body, 2]
            rigidGradient = mat22(scalar_t(0), -omega, omega, scalar_t(0))
            relativeVelocity = velocities[particle] - bodyVelocity
            relativeGradient = jacobians[particle] - rigidGradient
            identity = wp.identity(n=2, dtype=scalar_t)
            difference = vec2(scalar_t(0))
            gradient = rigidGradient
            if projected:
                reflection = identity - scalar_t(2) * normalPart
                velocityReflection = -identity
                if slip[body] != 0:
                    velocityReflection = reflection
                # Reflect the affine field anchored at this particle. In the
                # zero-gradient limit this recovers the constant mirror pair.
                difference = (velocityReflection * (relativeVelocity - scalar_t(2) * relativeGradient * offset)
                              - relativeVelocity)
                gradient += velocityReflection * relativeGradient * reflection
            else:
                trace = vec2(scalar_t(0))
                extension = relativeGradient * normalPart
                if slip[body] != 0:
                    tangentPart = identity - normalPart
                    trace = tangentPart * (relativeVelocity - relativeGradient * offset)
                    extension = tangentPart * relativeGradient * tangentPart + normalPart * extension
                difference = trace + extension * offset - relativeVelocity
                gradient += extension
            for j in range(candidate, int(contact.end)):
                hit = fb.element_interaction(rows, particle, j)
                if hit.active:
                    term = vec2(scalar_t(0))
                    if projected:
                        term = scale * fb.projected_affine(rows, particle, hit, kernel, difference, gradient)
                    else:
                        term = scale * fb.affine_laplacian(rows, particle, hit, kernel, difference, gradient)
                    total += term
                    if forces.shape[0] != 0:
                        force = -masses[particle] * term
                        wp.atomic_add(forces, int(hit.element), 0, force[0])
                        wp.atomic_add(forces, int(hit.element), 1, force[1])
                        if projected:
                            lever = hit.query - hit.centre
                            wp.atomic_add(forces, int(hit.element), 2, lever[0]*force[1] - lever[1]*force[0])
        candidate = int(contact.end)
    acceleration[particle] += total


def requireAffineViscosityWall(state, config, schemeConfig, *, projected=False):
    """Validate and prepare the requested affine viscosity contraction."""
    diffusion = schemeConfig.diffusionParams
    if not diffusion.inviscid:
        raise NotImplementedError("Affine element viscosity currently requires artificial viscosity.")
    if projected and diffusion.approachOnly:
        raise NotImplementedError("Affine projected viscosity currently requires the two-sided pair law.")
    for body in state.rigidBodies:
        if body.discretization is None:
            continue
        if body.discretization.kind not in ("triangles", "polygons"):
            raise NotImplementedError("Affine element viscosity currently requires straight-sided walls.")
        if body.kind not in (BCType.noSlip, BCType.freeSlip):
            raise NotImplementedError(f"No affine element viscosity for {body.kind.name}.")
    fb.require_surface_contact(state.rigidBodies)
    terms = ((fb.Term.projected_affine,) if projected
             else (fb.Term.kernel_laplacian, fb.Term.laplacian_first_moment))
    fb.require_terms(state.rigidBodies, terms, config.kernel, config.domain)
    return deviceConstant([int(body.kind == BCType.freeSlip) for body in state.rigidBodies],
                          torch.int32, state.positions.device)


def affineViscosityWallAcceleration(boundary, state, config, schemeConfig, velocityJacobian, slip,
                                   stageLoads=None, *, projected=False):
    """Observe the affine wall acceleration and reaction.

    Projected mode uses the unregularized two-sided particle kernel and
    the mirrored density rho_b = rho_i. The scalar Laplacian mode is the
    earlier comparison. Prepare the same mode in requireAffineViscosityWall.

    Supply the fluid velocity Jacobian with components dv_a/dx_b and the
    slip metadata from requireAffineViscosityWall. Each body's closest
    surface supplies the reflection plane. This is exact for a single
    planar face in support, with a local tangent approximation at corners.
    If supplied, stageLoads belongs to this evaluation.
    """
    acceleration = state.velocities.new_zeros(state.velocities.shape)
    if stageLoads is None:
        empty = wp.empty((0, 2), dtype=scalar_t, device=str(state.positions.device))
        forces = dict.fromkeys(boundary.lists, empty)
    else:
        sections = elementLoads(stageLoads, boundary, BodyLoadChannel.viscous, includeTorque=projected)
        forces = {kind: wp.from_torch(values) for kind, values in sections.items()}
    fluid = schemeConfig.fluid
    coefficient = fluid.restDensity * fluid.fixedSoundSpeed * schemeConfig.diffusionParams.inviscidAlpha
    result = wp.from_torch(acceleration, dtype=vec2)
    boundary.evaluate(dict.fromkeys(boundary.lists, _affineViscosityWall), state.positions,
                      state.supports, config.domain,
                      inputs=(wp.from_torch(state.kinds), wp.from_torch(state.velocities, dtype=vec2),
                              wp.from_torch(velocityJacobian, dtype=mat22), wp.from_torch(state.densities),
                              wp.from_torch(state.masses), wp.from_torch(state.bodyVelocities),
                              wp.from_torch(slip), int(config.kernel.value), scalar_t(coefficient), projected),
                      outputs={kind: (result, section) for kind, section in forces.items()})
    return acceleration
