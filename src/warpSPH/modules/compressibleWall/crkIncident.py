"""Validate compressible element walls and prepare the stage incident gas."""

import torch
import warp as wp
from warpSPHCore import KernelFunctions, SupportScheme
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries import fluxbridge as fb

from ...enumTypes import AdaptiveSupportScheme, EnergyScheme, ViscositySwitch
from ...rigidBody.elements import _needsRebuild, buildBoundaryAdjacency
from ..crk.analytic import CRKContinuation


def requireCRKWalls(state, config, scheme):
    """Check the solver and the roster before building element candidates."""
    from ...configurations.crkSPH import CRKSPHConfig
    from ...configurations.compSPHConfig import CompSPHConfig
    from ...configurations.pesph import PESPHConfig
    from ...configurations.meshless import AUTO_TEMPORAL_SCHEME, MeshlessConfig, resolve_temporal_scheme
    from ...enumTypes import PESPHVariant
    dim = config.domain.dim
    crk = isinstance(scheme, CRKSPHConfig)
    if dim not in (1, 2) or (dim == 2 and crk and not scheme.crkReflectGas):
        raise NotImplementedError('Compressible element walls support intervals and planar reflected gas')
    if (config.kernel != KernelFunctions.B7 or config.calibrateNormalization
            or config.densityCorrection.enabled or bool(config.domain.periodic.any())):
        raise NotImplementedError('Element walls require nonperiodic B7 without lattice corrections')
    meshless = isinstance(scheme, MeshlessConfig)
    if meshless:
        if (scheme.order not in (1, 2) or scheme.closure != 'none' or scheme.materials is not None
                or resolve_temporal_scheme(scheme) != AUTO_TEMPORAL_SCHEME[scheme.mode]):
            raise NotImplementedError('Reflected walls require single-gas order 1 or 2, closure none and the '
                                      'standard time scheme (MFM SSPRK or MFV Hancock)')
    elif (scheme.materials is not None or scheme.backgroundPressure != 0 or scheme.boundaryConditions
            or not scheme.wallRiemannState or scheme.wallSlip != 'freeSlip' or scheme.wallLatticeSupport is not None):
        raise NotImplementedError('Element walls require free-slip Riemann traction and a single ideal gas')
    if isinstance(scheme, PESPHConfig):
        if scheme.variant != PESPHVariant.PressureEnergy:
            raise NotImplementedError('Element PESPH walls require the pressure-energy variant')
    elif not meshless:
        if (scheme.adaptiveSupportScheme != AdaptiveSupportScheme.Owen or scheme.adaptiveSupportIterations != 1
                or scheme.owenTable != 'lattice' or scheme.owenMaterialWeights or scheme.adaptiveSupportCorrections):
            raise NotImplementedError('Element walls require one unweighted lattice Owen iteration without grad-h')
        if config.supportMode not in (SupportScheme.Gather, SupportScheme.KernelMeanSymmetric):
            raise NotImplementedError('Reflected density supports Gather and KernelMeanSymmetric')
    if isinstance(scheme, (CompSPHConfig, CRKSPHConfig)) and (
            not scheme.compatibleEnergy or scheme.energyScheme != EnergyScheme.CRK or config.supportVolumeClamp == 'off'):
        raise NotImplementedError('These element walls require compatible CRK work and the volume clamp')
    if crk and (config.supportMode != SupportScheme.KernelMeanSymmetric or scheme.crkDensityPolicy != 'legacy'
                or scheme.crkEvolution != 'summation' or scheme.crkViscosityGradient != 'current'
                or scheme.viscositySwitchParams.scheme != ViscositySwitch.NoneSwitch
                or scheme.crkEnergyPartition != 'native' or scheme.crkEnergyPredictor != 'raw'):
        raise NotImplementedError('CRK element walls require KernelMeanSymmetric, legacy summation and compatible CRK work')
    bodies = state.rigidBodies
    dofs = 1 if dim == 1 else 3
    if (any(body.discretization is None or body.dynamic or body.prescribedAcceleration is not None
            for body in bodies)
            or state.bodyPoses is None or state.bodyPoses.shape != (len(bodies), dofs)
            or state.bodyVelocities is None or state.bodyVelocities.shape != (len(bodies), dofs)
            or (state.bodyAccelerations is not None and bool(state.bodyAccelerations.any()))
            or bool(state.kinds.any())):
        raise NotImplementedError('Compressible element walls require constant-velocity element bodies and gas rows only')
    if dim == 1:
        fb.require_terms(bodies, {fb.Term.CRK_MOMENTS}, config.kernel, config.domain)
        if len(bodies) != 2 or any(body.discretization.points.shape != (1, 2) for body in bodies):
            raise NotImplementedError('CRK intervals require two single-face bodies')
        if crk and not scheme.crkReflectGas and bool(state.bodyVelocities.any()):
            raise NotImplementedError('Translating intervals require the reflected gas prescription')
    else:
        if bool(state.bodyVelocities[:, 2].any()):
            raise NotImplementedError('Reflected walls support translation only')
        fb.require_terms(bodies, {fb.Term.reflected_image, fb.Term.kernel_gradient}, config.kernel, config.domain)


@wp.kernel
def _incident(rows: fb.InteractionRows1D, masses: wp.array(dtype=scalar_t),
              velocities: wp.array2d(dtype=scalar_t), kernel: int,
              radius: wp.array(dtype=scalar_t), number: wp.array(dtype=scalar_t),
              mass: wp.array(dtype=scalar_t), velocity: wp.array(dtype=scalar_t)):
    b = wp.tid()
    if rows.status[0] != 0:
        return
    face = rows.points[b, 0]
    extent = rows.points[b, 1][0] - face[0]
    if extent == scalar_t(0):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
        return
    normal = wp.sign(extent)
    total = scalar_t(0.0)
    moment = scalar_t(0.0)
    for i in range(rows.positions.shape[0]):
        for k in range(fb.interaction_count(rows, i)):
            hit = fb.element_interaction(rows, i, k)
            if int(hit.element) == b:
                r = face - hit.query
                if r[0] * normal < scalar_t(0.0):
                    wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
                    return
                h = rows.supports[i]
                weight = sphKernel_(r, h, kernel)
                total += weight
                moment += weight * h
    if not (total > scalar_t(0.0) and wp.isfinite(moment)):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
        return
    h_face = moment / total
    # The factor two below integrates the occupied half-kernel. The
    # opposite gas endpoint must be outside that support.
    width = normal * (face[0] - rows.points[1 - b, 0][0])
    if not (h_face > scalar_t(0.0) and h_face <= width):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
        return
    radius[b] = h_face
    # The endpoint pressure still uses the common face radius. Reflected
    # sums take mass, velocity, volume and source support from each donor.
    if not number:
        return
    count = scalar_t(0.0)
    rho = scalar_t(0.0)
    speed = scalar_t(0.0)
    for i in range(rows.positions.shape[0]):
        for k in range(fb.interaction_count(rows, i)):
            hit = fb.element_interaction(rows, i, k)
            if int(hit.element) == b:
                g = sphKernel_(face - hit.query, h_face, kernel)
                count += g
                rho += masses[i] * g
                speed += velocities[i, 0] * g
    if not (count > scalar_t(0.0) and rho > scalar_t(0.0) and wp.isfinite(speed)):
        wp.atomic_or(rows.status, 0, wp.static(fb.INVALID))
        return
    number[b] = scalar_t(2.0) * count
    mass[b] = rho / count
    velocity[b] = -speed / count


def _reflectionDepth(state, domain, groups, status):
    depth = state.supports.new_zeros(1)
    fb.evaluate(groups, state.positions, state.supports, domain,
                operation={'polygons': fb.validate_reflection, 'discs': fb.validate_reflection},
                status=status, outputs=[wp.from_torch(depth)])
    return depth


def requireCRKReflection(state, domain, groups):
    """Check the placed planar chart during setup, before searching it."""
    status = state.supports.new_zeros(1, dtype=torch.int32)
    _reflectionDepth(state, domain, groups, status)
    _needsRebuild(status.tolist())


def validateCRKReflection(state, domain, boundary):
    """Recheck the chart and search margin at the integrated body poses."""
    status = boundary.status[:1]
    for k in range(1, len(boundary.lists)):
        status.bitwise_or_(boundary.status[k:k+1])
    depth = _reflectionDepth(state, domain, boundary.groups, status)
    return CRKContinuation(boundary.lists, status, None, None, None, None, depth=depth)


def prepareCRKWalls(system, config, *, reflected, searchSupports=None):
    state = system.state
    # The one admitted lattice Owen update caps H at four times its
    # incoming maximum. The volume clamp can only shrink it.
    maximum = 4 * state.supports.amax() if searchSupports is None else searchSupports.amax()
    if config.domain.dim == 2:
        status = state.supports.new_zeros(1, dtype=torch.int32)
        depth = None

        def envelope(groups):
            nonlocal depth
            depth = _reflectionDepth(state, config.domain, groups, status)
            # A convex obstacle's image samples faces up to twice its
            # interior clearance from the image, in addition to the support.
            reach = 3 * maximum if 'polygons' in groups and len(groups['polygons']) > 4 else maximum
            return (reach + 2 * depth).expand_as(state.supports).contiguous()
    else:
        envelope = maximum.expand_as(state.supports).contiguous()
    boundary = buildBoundaryAdjacency(state, config.domain, system.boundaryAdjacency,
                                      verletScale=config.verletScale, searchSupports=envelope)
    system.boundaryAdjacency = boundary
    if config.domain.dim == 2:
        for k in range(len(boundary.lists)):
            status.bitwise_or_(boundary.status[k:k+1])
        boundary.status[:1].copy_(status)
        return CRKContinuation(boundary.lists, boundary.status[:1], None, None, None, None, depth=depth)
    size = len(boundary.groups['intervals'])
    fields = [state.supports.new_zeros(size)]
    fields.extend([None] * 3 if reflected else [state.supports.new_zeros(size) for _ in range(3)])
    fb.evaluate(boundary.lists, state.positions, state.supports, config.domain,
                operation={'intervals': _incident}, status=boundary.status, by_element=True,
                inputs=[None if reflected else wp.from_torch(state.masses),
                        None if reflected else wp.from_torch(state.velocities), config.kernel.value],
                outputs=[wp.from_torch(field) if field is not None else None for field in fields])
    return CRKContinuation(boundary.lists, boundary.status, *fields)
