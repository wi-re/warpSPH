"""Pressure force of non-particle wall elements on the fluid, and its reaction.

For the particle pairs, `computePressureForceSurfaceAware` evaluates
`a_i = -(1/rho_i) sum_j (m_j/rho_j) p_ij grad_i W_ij`. An element `E` of
body `b` contributes `a_iE = -(1/rho_i) p_iE G_iE`, with `G_iE` the integral
of `grad_x W(x_i - y, h_i)` over the element's solid within the support and
`p_iE` the configured pair pressure with the wall pressure replaced by the
body's contact pressure

    P^c_ib = P_i + grad P_i . (x^c_ib - x_i),

where `x^c_ib` is the closest point of body `b` to the query and `grad P_i`
the renormalized pressure gradient. Every element of the body uses the same
contact pressure for this query. The `symmetric` form takes the rest density
`rho_0` as the wall density. The element takes the opposite force,
`F_iE = (m_i/rho_i) p_iE G_iE`. Since `grad_x W` is parallel to `x_i - y`
and `p_iE` is constant on the element, each contribution acts along a line
through `x_i`, so the torque about the body centre is `(x_i - c_b) x F_iE`.
Only fluid rows act on the elements.

A renormalized force applies the query's gated matrix `L_i`, constant along
the row: `a_iE = -(1/rho_i) p_iE L_i G_iE`. The reaction `L_i grad_x W` is no
longer central. With `grad_x W = K_1 y`, `y = s - x_i`, its torque is
`(x_i - c_b) x F_iE + (m_i/rho_i) p_iE sum_ab C_ab (e_a x L_i e_b)`, and with
`C = λI + B`, `B = C - λI` (`fb.kernel_affine_trace`, `B_ab = -int y_a W n_b`),
the `λ` part vanishes for the symmetric `L_i`, leaving
`(m_i/rho_i) p_iE [(L_i B^T)_yx - (L_i B^T)_xy]`.
"""

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec2
from ...enumTypes import PressureForceScheme
from warpSPHCore.wp_type_config import scalar_t

__all__ = ['PRESSURE_TERMS', 'pressureTerms', 'requirePressureWall', 'requirePressureDomains',
           'pressureWallAcceleration']

#: The analytic terms the pressure wall requests; a renormalized force adds C - λI.
PRESSURE_TERMS = (fb.Term.kernel_gradient,)


def pressureTerms(schemeConfig):
    """The terms the configured pressure force requests."""
    if getattr(schemeConfig, 'pressureForceRenormalized', False):
        return PRESSURE_TERMS + (fb.Term.affine_gradient_trace,)
    return PRESSURE_TERMS

# The pair pressures that have an element form: the wall pressure is the
# contact pressure, and `symmetric` takes the rest density as the wall's.
_FORMS = (PressureForceScheme.conservative, PressureForceScheme.nonConservative,
          PressureForceScheme.Antuono, PressureForceScheme.i, PressureForceScheme.j,
          PressureForceScheme.symmetric)


@wp.func
def _pairPressure(form: wp.int32, pressure: scalar_t, contact: scalar_t, surface: wp.int32,
                  density: scalar_t, restDensity: scalar_t) -> scalar_t:
    """The pair pressure of `_warp_surfaceAware` with `P_j` the contact pressure.

    `symmetric` is Monaghan's `(P_j/rho_j^2 + P_i/rho_i^2) rho_i rho_j`, with
    `rho_j` the rest density, the wall density of the element closure. After
    the caller's `-(1/rho_i)` it gives `-rho_0 (P^c/rho_0^2 + P_i/rho_i^2) G`,
    and at uniform density it is `P^c + P_i`, the `nonConservative` pair.
    """
    if form == wp.static(wp.int32(PressureForceScheme.symmetric.value)):
        return (contact / (restDensity * restDensity) + pressure / (density * density)) * (restDensity * density)
    if form == wp.static(wp.int32(PressureForceScheme.conservative.value)):
        return contact - pressure
    if form == wp.static(wp.int32(PressureForceScheme.nonConservative.value)):
        return contact + pressure
    if form == wp.static(wp.int32(PressureForceScheme.Antuono.value)):
        if pressure >= scalar_t(0) or surface == 1:
            return contact + pressure
        return contact - pressure
    if form == wp.static(wp.int32(PressureForceScheme.i.value)):
        return pressure
    return contact


@wp.kernel(enable_backward=False)
def _pressureWall(
    rows: fb.InteractionRows,
    kinds: wp.array(dtype=wp.int32),
    masses: wp.array(dtype=scalar_t),
    densities: wp.array(dtype=scalar_t),
    pressures: wp.array(dtype=scalar_t),
    gradients: wp.array(dtype=vec2),
    surface: wp.array(dtype=wp.int32),
    matrices: wp.array(dtype=mat22),
    form: wp.int32,
    restDensity: scalar_t,
    kernel: wp.int32,
    acceleration: wp.array(dtype=vec2),
    elementLoads: wp.array2d(dtype=scalar_t),
):
    particle = wp.tid()
    if kinds[particle] != 0:
        return
    pressure = pressures[particle]
    gradient = gradients[particle]
    volume = masses[particle] / densities[particle]
    renormalized = matrices.shape[0] != 0
    total = vec2(scalar_t(0), scalar_t(0))
    count = fb.interaction_count(rows, particle)
    candidate = int(0)
    while candidate < count:
        contact = fb.body_contact(rows, particle, candidate)
        pair = _pairPressure(form, pressure, pressure + wp.dot(gradient, contact.offset),
                             surface[particle], densities[particle], restDensity)
        for neighbor in range(candidate, int(contact.end)):
            hit = fb.element_interaction(rows, particle, neighbor)
            if hit.active:
                gradientTerm = fb.kernel_gradient(rows, particle, hit, kernel)
                if renormalized:
                    gradientTerm = matrices[particle] * gradientTerm
                term = pair * gradientTerm
                total += term
                force = volume * term
                lever = hit.query - hit.centre
                torque = lever[0] * force[1] - lever[1] * force[0]
                if renormalized:
                    # The non-central part of L_i K_1 y over the element.
                    skew = matrices[particle] * wp.transpose(fb.kernel_affine_trace(rows, particle, hit, kernel))
                    torque += volume * pair * (skew[1, 0] - skew[0, 1])
                element = int(hit.element)
                wp.atomic_add(elementLoads, element, 0, force[0])
                wp.atomic_add(elementLoads, element, 1, force[1])
                wp.atomic_add(elementLoads, element, 2, torque)
        candidate = int(contact.end)
    acceleration[particle] = acceleration[particle] - total / densities[particle]


def requirePressureWall(state, config, schemeConfig):
    """Reject a pressure form, roster, kernel or dimension the element pressure cannot evaluate.

    Decided on the host before the first boundary search.
    """
    if schemeConfig.pressureForceTerm not in _FORMS:
        raise NotImplementedError(
            f'No element wall form of the {schemeConfig.pressureForceTerm.name} pressure force')
    fb.require_terms(state.rigidBodies, pressureTerms(schemeConfig), config.kernel, config.domain)


def requirePressureDomains(boundary, state, schemeConfig):
    """Reject an element outside the pressure terms' support domain.

    `boundary` holds the element groups placed for `state`, the state that
    takes the first step; delta-SPH keeps its supports constant.
    """
    fb.require_term_domains(boundary.groups, pressureTerms(schemeConfig), state.supports)


def pressureWallAcceleration(boundary, state, config, schemeConfig, pressureGradients, stageLoads=None,
                             renormalizationState=None):
    """Element-wall pressure acceleration of every fluid row of `state`.

    `boundary` is the stage's `BoundaryAdjacency`, prepared from `state`'s
    body poses. `pressureGradients` is the stage's renormalized pressure
    gradient `(N, d)`. The pair pressure is `schemeConfig.pressureForceTerm`,
    checked by `requirePressureWall`, with the Antuono switch from
    `state.surfaceIndicators` and `schemeConfig.fluid.restDensity` as the
    `symmetric` wall density. With `stageLoads`, each element's reaction
    force and torque about its body centre are added to its pressure
    section. Non-fluid rows are zero. All discretizations add into the same
    rows. With `schemeConfig.pressureForceRenormalized`, `renormalizationState`
    holds the gated matrices the sampled pressure force applies.
    """
    from ...rigidBody.loads import BodyLoadChannel, elementLoads

    acceleration = state.velocities.new_zeros(state.velocities.shape)
    sections = (elementLoads(stageLoads, boundary, BodyLoadChannel.pressure) if stageLoads is not None
                else {kind: acceleration.new_zeros((len(boundary.groups[kind]), 3)) for kind in boundary.lists})
    surface = state.surfaceIndicators
    if surface is None:
        surface = torch.zeros_like(state.kinds)
    if getattr(schemeConfig, 'pressureForceRenormalized', False):
        matrices = wp.from_torch(renormalizationState.renormalizationMatrices.contiguous(), dtype=mat22)
    else:
        matrices = wp.empty(0, dtype=mat22, device=str(state.positions.device))
    form = int(schemeConfig.pressureForceTerm.value)
    restDensity = float(schemeConfig.fluid.restDensity)
    inputs = (
        wp.from_torch(state.kinds),
        wp.from_torch(state.masses),
        wp.from_torch(state.densities),
        wp.from_torch(state.pressures),
        wp.from_torch(pressureGradients.contiguous(), dtype=vec2),
        wp.from_torch(surface.to(torch.int32)),
        matrices,
        form,
        scalar_t(restDensity),
        int(config.kernel.value),
    )
    rates = wp.from_torch(acceleration, dtype=vec2)
    boundary.evaluate(dict.fromkeys(boundary.lists, _pressureWall), state.positions, state.supports, config.domain,
                      inputs=inputs, outputs={kind: (rates, wp.from_torch(sections[kind])) for kind in boundary.lists})
    return acceleration
