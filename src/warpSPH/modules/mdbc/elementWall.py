"""Read-only contact-normal impulse for non-particle walls."""
import torch
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2

from ...rigidBody.transformation import rigidVelocityAtOffset
from ...utils.syncFree import deviceConstant
from ._warp_nopenshift import contactImpulseFactor


@wp.kernel(enable_backward=False)
def _elementWallImpulse(rows: fb.InteractionRows, kinds: wp.array(dtype=wp.int32),
                        velocities: wp.array(dtype=vec2),
                        bodyVelocities: wp.array2d(dtype=scalar_t),
                        spacing: wp.array(dtype=scalar_t),
                        impulse: wp.array(dtype=vec2)):
    particle = wp.tid()
    if kinds[particle] != 0:
        return
    correction = impulse[particle]
    dx = spacing[0]
    count = fb.interaction_count(rows, particle)
    candidate = int(0)
    while candidate < count:
        contact = fb.body_surface_contact(rows, particle, candidate)
        candidate = int(contact.end)
        if contact.active and contact.gap < scalar_t(0.25) * dx:
            wallVelocity = rigidVelocityAtOffset(bodyVelocities, int(contact.body), contact.lever)
            incident = wp.dot(velocities[particle] - wallVelocity, contact.normal)
            if incident < scalar_t(0):
                factor = contactImpulseFactor(scalar_t(0.5) + contact.gap / dx)
                correction = correction - factor * incident * contact.normal
    impulse[particle] = correction


def requireImpulseWall(state, config, schemeConfig):
    if schemeConfig.mdbcNoPenShiftMode == 'impulse':
        fb.require_surface_contact(state.rigidBodies)
        # Prepare the existing device constant before an accepted step can
        # call the impulse. The first host-to-device copy belongs to setup.
        if not isinstance(config.dx, torch.Tensor):
            deviceConstant([config.dx], state.velocities.dtype, state.velocities.device)


def elementWallImpulse(boundary, state, config):
    """Evaluate the velocity correction at the shifted accepted positions."""
    correction = torch.zeros_like(state.velocities)
    dx = config.dx
    spacing = dx.reshape(1) if isinstance(dx, torch.Tensor) else deviceConstant(
        [dx], state.velocities.dtype, state.velocities.device)
    boundary.evaluate(dict.fromkeys(boundary.lists, _elementWallImpulse), state.positions,
                      state.supports, config.domain,
                      inputs=(wp.from_torch(state.kinds), wp.from_torch(state.velocities, dtype=vec2),
                              wp.from_torch(state.bodyVelocities), wp.from_torch(spacing)),
                      outputs=(wp.from_torch(correction, dtype=vec2),))
    return correction
