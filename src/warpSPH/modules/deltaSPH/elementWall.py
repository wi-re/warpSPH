"""Read-only no-slip mirror viscosity of non-particle wall elements."""

import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore.kernels.properties import sphKernel_xi
from warpSPHCore.wp_type_config import scalar_t

from ...configurations.region import BCType
from ...rigidBody.loads import BodyLoadChannel, elementLoads
from ...rigidBody.transformation import rigidVelocityAtOffset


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
    alpha: scalar_t,
    soundSpeed: scalar_t,
    acceleration: wp.array(dtype=vec2),
    forces: wp.array2d(dtype=scalar_t),
):
    particle = wp.tid()
    candidates = fb.interaction_count(rows, particle)
    if candidates == 0 or kinds[particle] != 0:
        return
    scale = -(restDensity * alpha * soundSpeed) * rows.supports[particle] / (
        scalar_t(4) * sphKernel_xi(kernel, 2) * densities[particle])
    total = vec2(scalar_t(0))
    for candidate in range(candidates):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            wall = rigidVelocityAtOffset(bodyVelocities, int(hit.body), hit.query - hit.centre)
            laplacian = fb.kernel_laplacian(rows, particle, hit, kernel)
            term = (scale * laplacian) * (velocities[particle] - wall)
            total += term
            if forces.shape[0] != 0:
                force = -masses[particle] * term
                wp.atomic_add(forces, int(hit.element), 0, force[0])
                wp.atomic_add(forces, int(hit.element), 1, force[1])
    acceleration[particle] += total


def requireViscosityWall(state, config, schemeConfig):
    """Declare the wall term selected by the current fluid viscosity law."""
    diffusion = schemeConfig.diffusionParams
    if not diffusion.inviscid:
        if diffusion.viscidNu != 0:
            raise NotImplementedError("Physical viscosity has no element wall evaluator")
        return
    if diffusion.inviscidAlpha == 0:
        return
    for body in state.rigidBodies:
        if body.discretization is not None and body.kind not in (BCType.constant, BCType.noSlip):
            raise NotImplementedError(f"No element mirror-viscosity closure for {body.kind.name}")
    fb.require_terms(state.rigidBodies, (fb.Term.kernel_laplacian,), config.kernel, config.domain)


def viscosityWallAcceleration(boundary, state, config, schemeConfig, stageLoads=None):
    """Read-only artificial-viscosity mirror acceleration and element reaction force.

    Each element contributes -2 rho_0 nu_alpha L_0 (v_i - u_b(x_i)) / rho_i,
    with nu_alpha = alpha c h_i / (8 xi). Element loads contain the two
    force components. Distributed torque needs the first Laplacian moment.
    """
    diffusion = schemeConfig.diffusionParams
    if not diffusion.inviscid or diffusion.inviscidAlpha == 0:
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
                              scalar_t(fluid.restDensity), scalar_t(diffusion.inviscidAlpha),
                              scalar_t(fluid.fixedSoundSpeed)),
                      outputs={kind: (result, section) for kind, section in forces.items()})
    return acceleration
