"""Geometry-only analytic wall contribution to velocity diffusion."""

import torch
from warpSPHCore import KernelFunctions
from ...boundary.provider import bindBodies
from ...configurations.region import BCType
from .wallTerms import viscousPrefactor
from ...utils.syncFree import deviceConstant


def mirrorViscousAcceleration(velocity, wallVelocity, normal, laplacian, *,
                             viscosity, wallVolume, density, freeSlip, approachOnly=False, coefficient=None):
    """The shared local mirror closure for a solid Laplacian integral."""
    relative = velocity - wallVelocity
    if freeSlip:
        speed = (relative * normal).sum(-1, keepdim=True)
        if approachOnly:
            speed = speed.clamp_max(0)
        relative = speed * normal
    if coefficient is None:
        coefficient = -2 * viscosity * wallVolume
    return (coefficient * laplacian / density)[:, None] * relative


def computeWallViscosity(state, config, schemeConfig, wall=None, *, perBody=False, approachOnly=None, support=None, returnParts=False):
    """Integrate the mirrored wall velocity without evaluating wall pressure.

    Free slip preserves tangential relative velocity and reverses its normal
    component. No slip reverses both. The existing analytic wall Laplacian
    integrates this local mirror closure, with the shared pair coefficient.
    ``returnParts`` returns ``(total, per_body)`` from this evaluation, retaining
    the sequential body sum and the same live graph for both consumers. It is
    mutually exclusive with ``perBody``; neither result is cached on the wall.
    """
    if perBody and returnParts:
        raise ValueError('perBody and returnParts are mutually exclusive')
    from warpSPHBoundaries.scene.viscosity import lap_factor
    provider = schemeConfig.boundaryProvider
    bodies = getattr(provider, 'rigidBodies', schemeConfig.rigidBodies)
    single = state.velocities.dtype == torch.float32
    dtype = torch.float32 if single else torch.float64
    velocity = state.velocities.to(dtype)
    if wall is None:
        bindBodies(provider, bodies)
        if support is None:
            support = float(state.supports.max())
        integrals = provider.aggregate(state, support, config.kernel, laplacian=True)
        kinematics = provider.scene.kinematics(state.positions.double())
        packing = float(getattr(schemeConfig, 'analyticWallMass', 1.0))
    else:
        support, integrals, kinematics, packing = wall.support, wall.agg, wall.kin, wall.wm
    if approachOnly is None:
        approachOnly = schemeConfig.diffusionParams.approachOnly
    tensorSupport = isinstance(support, torch.Tensor)
    factor = viscousPrefactor(schemeConfig, config, 1. if tensorSupport else support)
    family = {KernelFunctions.Wendland2: 'w2', KernelFunctions.Wendland4: 'w4'}[config.kernel]
    coefficient = None
    if single or tensorSupport:
        # Geometry still supplies mixed-precision channels; cast once at the
        # closure boundary. Tensor support remains live in both coefficients.
        def scalar(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=velocity.device, dtype=dtype)
            return deviceConstant([value], dtype, velocity.device)[0]
        if tensorSupport:
            h = scalar(support)
            lapScale = scalar(lap_factor(1., family)) / h.square()
            factor = scalar(factor)
            if schemeConfig.diffusionParams.inviscid:
                factor = factor * h
        else:
            lapScale = scalar(lap_factor(support, family))
        if tensorSupport or isinstance(packing, torch.Tensor):
            viscosity = scalar(factor) * scalar(.125)
            packing = scalar(packing)
            coefficient = scalar(-2) * viscosity * packing
        else:
            # Fixed configuration work is prepared once, as in the reference.
            # Live tensor controls take the differentiable FP32 branch above.
            viscosity = factor / 8
            coefficient = scalar(-2 * viscosity * packing)
        laplacian = lapScale * integrals.out['lap'].to(dtype)
    else:
        laplacian = lap_factor(support, family) * integrals.out['lap']
        viscosity = factor / 8
    acceleration = torch.zeros_like(velocity)
    parts = []
    for bi, body in enumerate(bodies):
        if body.kind == BCType.extended:
            raise NotImplementedError('Extended boundary velocity has no analytic viscosity closure')
        normal = torch.zeros_like(velocity)
        if body.kind == BCType.freeSlip:
            _, normal, covered = provider.signed_distance(state.positions, body=bi)
            # Test coverage before a mixed tiny channel can round to FP32 zero.
            needsNormal = (integrals.out['lap'][bi] != 0) if single else (laplacian[bi] != 0)
            if bool((~covered & needsNormal).any()):
                raise ValueError('Free-slip viscosity requires a covered analytic surface normal')
        normal = normal.to(dtype)
        wallVelocity = torch.zeros_like(velocity) if body.kind == BCType.zeros else kinematics.velocity[bi].to(dtype)
        part = mirrorViscousAcceleration(velocity, wallVelocity, normal, laplacian[bi],
            viscosity=viscosity, wallVolume=packing, density=state.densities.to(dtype),
            freeSlip=body.kind == BCType.freeSlip, approachOnly=approachOnly, coefficient=coefficient)
        acceleration += part
        parts.append(part)
    fluid = (state.kinds == 0)[:, None]
    def masked(result):
        return torch.where(fluid, result.to(state.velocities), 0)
    if returnParts:
        return masked(acceleration), masked(torch.stack(parts))
    return masked(torch.stack(parts) if perBody else acceleration)
