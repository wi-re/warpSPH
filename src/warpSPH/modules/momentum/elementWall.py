"""Continuity-equation contribution of non-particle wall elements.

For the particle pairs, `computeMomentum` evaluates
`-rho_i sum_j V_j (v_j - v_i) . grad_i W_ij`. An element body `b`
contributes `-rho_i (u_b(x_i) - v_i) . G_b(x_i)`, where `G_b` is the
integral of `grad_x W(x_i - y, h_i)` over the body's solid within the
support. Since `grad_x W` is parallel to `x_i - y`, the body's rigid
velocity `u_b = v_b + omega_b x (x - c_b)` enters only at the query. The
library evaluates `G` per element; the body coefficient is applied while
the element's body is known. The mirrored closure doubles the relative
velocity contribution and pairs it with the element pressure sum 2 p_i.
Units are density per time.
"""

import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore.wp_type_config import scalar_t

from ...rigidBody.transformation import rigidVelocityAtOffset

__all__ = ['requireContinuityWall', 'requireContinuityDomains', 'continuityWallRate']


@wp.kernel(enable_backward=False)
def _continuityWall(
    rows: fb.InteractionRows,
    densities: wp.array(dtype=scalar_t),
    velocities: wp.array(dtype=vec2),
    bodyVelocities: wp.array2d(dtype=scalar_t),
    kernel: wp.int32,
    velocityFactor: scalar_t,
    rate: wp.array(dtype=scalar_t),
):
    particle = wp.tid()
    velocity = velocities[particle]
    total = scalar_t(0)
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            wall = rigidVelocityAtOffset(bodyVelocities, int(hit.body), hit.query - hit.centre)
            total += wp.dot(wall - velocity, fb.kernel_gradient(rows, particle, hit, kernel))
    rate[particle] = rate[particle] - velocityFactor * densities[particle] * total


#: The analytic terms the continuity wall requests.
CONTINUITY_TERMS = (fb.Term.kernel_gradient,)


def requireContinuityWall(state, config):
    """Reject a roster, kernel or dimension the continuity term cannot evaluate.

    Decided on the host from the roster's discretizations, before the first
    boundary search.
    """
    fb.require_terms(state.rigidBodies, CONTINUITY_TERMS, config.kernel, config.domain)


def requireContinuityDomains(boundary, state):
    """Reject an element outside the continuity term's support domain.

    `boundary` holds the element groups placed for `state`, the state that
    takes the first step; delta-SPH keeps its supports constant.
    """
    fb.require_term_domains(boundary.groups, CONTINUITY_TERMS, state.supports)


def continuityWallRate(boundary, state, domain, kernel, *, out=None, mirrored=False):
    """Element-wall continuity rate for every particle row of `state`.

    `boundary` is the stage's `BoundaryAdjacency`, prepared from `state`'s
    body poses. The rigid velocity comes from the state's `bodyVelocities`
    `(v_x, v_y, omega)`. `kernel` is the case's `config.kernel`, checked by
    `requireContinuityWall`. `out`, when given, is zeroed and reused. All
    discretizations add into the same rows.
    """
    rows = state.positions.shape[0]
    if out is None:
        out = state.densities.new_zeros(rows)
    else:
        out.zero_()
    operation = dict.fromkeys(boundary.lists, _continuityWall)
    boundary.evaluate(operation, state.positions, state.supports, domain, inputs=(
        wp.from_torch(state.densities),
        wp.from_torch(state.velocities, dtype=vec2),
        wp.from_torch(state.bodyVelocities),
        int(kernel.value), 2.0 if mirrored else 1.0,
    ), outputs=(wp.from_torch(out),))
    return out
