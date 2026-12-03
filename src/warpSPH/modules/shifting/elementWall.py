"""Read-only shift restricted by live non-particle wall contacts."""
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def _zeroElementShift(rows: fb.InteractionRows, kinds: wp.array(dtype=wp.int32),
                      shift: wp.array(dtype=vec2)):
    particle = wp.tid()
    if kinds[particle] != 0:
        return
    for candidate in range(fb.interaction_count(rows, particle)):
        if fb.element_interaction(rows, particle, candidate).active:
            shift[particle] = vec2(0)
            return


def elementWallShift(boundary, state, domain, shift):
    """Return the computed shift with live fluid-element contacts zeroed."""
    projected = shift.clone()
    boundary.evaluate(dict.fromkeys(boundary.lists, _zeroElementShift), state.positions,
                      state.supports, domain, inputs=(wp.from_torch(state.kinds),),
                      outputs=(wp.from_torch(projected, dtype=vec2),))
    return projected
