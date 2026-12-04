"""Read-only shift restricted by live non-particle wall contacts."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def _projectElementShift(rows: fb.InteractionRows, kinds: wp.array(dtype=wp.int32),
                         shift: wp.array(dtype=vec2)):
    particle = wp.tid()
    if kinds[particle] != 0:
        return
    projected = shift[particle]
    count = fb.interaction_count(rows, particle)
    candidate = int(0)
    while candidate < count:
        contact = fb.body_contact(rows, particle, candidate)
        candidate = int(contact.end)
        if contact.active:
            distance = wp.length(contact.offset)
            if distance == scalar_t(0):
                # At zero offset the occupied-set contact has no direction.
                shift[particle] = vec2(scalar_t(0))
                return
            normal = -contact.offset / distance
            inward = wp.dot(projected, normal)
            if inward < scalar_t(0):
                projected = projected - inward * normal
    shift[particle] = projected


def elementWallShift(boundary, state, domain, shift):
    """Return the read-only shift projected at each exterior body contact."""
    projected = shift.clone()
    boundary.evaluate(dict.fromkeys(boundary.lists, _projectElementShift), state.positions,
                      state.supports, domain, inputs=(wp.from_torch(state.kinds),),
                      outputs=(wp.from_torch(projected, dtype=vec2),))
    return projected
