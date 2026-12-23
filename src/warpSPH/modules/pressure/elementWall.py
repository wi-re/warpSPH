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
Only fluid rows act on the elements. With elementMirrorPressure the element
pair pressure is 2 P_i. It requires no reconstructed contact gradient. The
matching reflected continuity rate cancels its relative pressure work.

The opt-in renormalized force uses the query's gated matrix L_i.
Its pressure acceleration is available with the sampled surface matrices.
The pressure reaction is unmeasured: a distributed renormalized torque
does not in general balance the torque of the point fluid force.
"""

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec2
from warpSPHBoundaries.fluxbridge.types.interactions import ElementInteraction
from ...configurations.moduleConfigurations.surfaceDetection import NormalSource
from ...enumTypes import PressureForceScheme
from ._warp_surfaceAware import pairPressure
from warpSPHCore.wp_type_config import scalar_t

__all__ = ['PRESSURE_TERMS', 'requirePressureWall', 'pressureWallAcceleration']

PRESSURE_TERMS = (fb.Term.kernel_gradient,)


# The pair pressures that have an element form: the wall pressure is the
# contact pressure, and `symmetric` takes the rest density as the wall's.
_FORMS = (PressureForceScheme.conservative, PressureForceScheme.nonConservative,
          PressureForceScheme.Antuono, PressureForceScheme.i, PressureForceScheme.j,
          PressureForceScheme.symmetric)


@wp.func
def addPressureReaction(hit: ElementInteraction, force: vec2,
                        elementLoads: wp.array2d(dtype=scalar_t)):
    lever = hit.query - hit.centre
    torque = lever[0] * force[1] - lever[1] * force[0]
    element = int(hit.element)
    wp.atomic_add(elementLoads, element, 0, force[0])
    wp.atomic_add(elementLoads, element, 1, force[1])
    wp.atomic_add(elementLoads, element, 2, torque)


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
    density = densities[particle]
    renormalized = matrices.shape[0] != 0
    measure = elementLoads.shape[0] != 0
    total = vec2(scalar_t(0), scalar_t(0))
    count = fb.interaction_count(rows, particle)
    candidate = int(0)
    while candidate < count:
        end = candidate + 1
        pair = scalar_t(2) * pressure
        if gradients.shape[0] != 0:
            contact = fb.body_contact(rows, particle, candidate)
            end = int(contact.end)
            pair = pairPressure(form, pressure, pressure + wp.dot(gradients[particle], contact.offset),
                                surface[particle], density, restDensity)
        for neighbor in range(candidate, end):
            hit = fb.element_interaction(rows, particle, neighbor)
            if hit.active:
                gradientTerm = fb.kernel_gradient(rows, particle, hit, kernel)
                if renormalized:
                    gradientTerm = matrices[particle] * gradientTerm
                term = pair * gradientTerm
                total += term
                if measure:
                    force = (masses[particle] / density) * term
                    addPressureReaction(hit, force, elementLoads)
        candidate = end
    acceleration[particle] = acceleration[particle] - total / density


def requirePressureWall(state, config, schemeConfig):
    """Reject a pressure form, roster, kernel or dimension the element pressure cannot evaluate.

    Decided on the host before the first boundary search.
    """
    if schemeConfig.elementMirrorPressure and (schemeConfig.pressureForceTerm != PressureForceScheme.nonConservative
                                             or schemeConfig.pressureForceRenormalized):
        raise ValueError('Mirrored element pressure requires the unrenormalized fluid pressure sum')
    if schemeConfig.pressureForceTerm not in _FORMS:
        raise NotImplementedError(
            f'No element wall form of the {schemeConfig.pressureForceTerm.name} pressure force')
    if schemeConfig.pressureForceRenormalized:
        surface = schemeConfig.surfaceDetectionConfig
        if not surface.active or surface.normalSource not in (NormalSource.LambdaGrad, NormalSource.Maronne):
            raise NotImplementedError(
                'Renormalized element pressure requires active surface detection with LambdaGrad or Maronne normals')
    fb.require_terms(state.rigidBodies, PRESSURE_TERMS, config.kernel, config.domain)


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
    rows. The opt-in renormalized force uses the sampled operator's gated
    matrices and leaves its pressure load unmeasured.
    """
    from ...rigidBody.loads import BodyLoadChannel, elementLoads

    acceleration = state.velocities.new_zeros(state.velocities.shape)
    renormalized = schemeConfig.pressureForceRenormalized
    if stageLoads is not None and not renormalized:
        sections = elementLoads(stageLoads, boundary, BodyLoadChannel.pressure)
        reactions = {kind: wp.from_torch(section) for kind, section in sections.items()}
    else:
        empty = wp.empty((0, 3), dtype=scalar_t, device=str(state.positions.device))
        reactions = dict.fromkeys(boundary.lists, empty)
    surface = state.surfaceIndicators
    if surface is None:
        surface = torch.zeros_like(state.kinds)
    if renormalized:
        matrices = wp.from_torch(renormalizationState.renormalizationMatrices.contiguous(), dtype=mat22)
    else:
        matrices = wp.empty(0, dtype=mat22, device=str(state.positions.device))
    if schemeConfig.elementMirrorPressure:
        gradients = wp.empty(0, dtype=vec2, device=str(state.positions.device))
    else:
        gradients = wp.from_torch(pressureGradients.contiguous(), dtype=vec2)
    form = int(schemeConfig.pressureForceTerm.value)
    restDensity = float(schemeConfig.fluid.restDensity)
    inputs = (
        wp.from_torch(state.kinds),
        wp.from_torch(state.masses),
        wp.from_torch(state.densities),
        wp.from_torch(state.pressures),
        gradients,
        wp.from_torch(surface.to(torch.int32)),
        matrices,
        form,
        scalar_t(restDensity),
        int(config.kernel.value),
    )
    rates = wp.from_torch(acceleration, dtype=vec2)
    boundary.evaluate(dict.fromkeys(boundary.lists, _pressureWall), state.positions, state.supports, config.domain,
                      inputs=inputs, outputs={kind: (rates, section) for kind, section in reactions.items()})
    return acceleration
