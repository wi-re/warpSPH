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



def _checkCoverage(failure):
    """Consume one device status, or defer it until captured-step acceptance."""
    from ...utils.stepDecisions import recordingStepDecisions, StepDecision
    message = 'Free-slip viscosity requires a covered analytic surface normal'
    def check(values):
        if values[0]:
            raise ValueError(message)
        return False
    decisions = recordingStepDecisions()
    if decisions is not None:
        from ...utils.cudaGraph import _OUTER_CAPTURE
        if _OUTER_CAPTURE[0]:
            # Removing the host read exposed unqualified whole-step replay:
            # later static-tank replays diverge and moving poses fail validation.
            # Fixed-input component replay is qualified independently below.
            raise RuntimeError('Whole-step analytic free-slip replay is not qualified; use eager steps or fixed-input capture')
        decisions.append(StepDecision(failure, check, lambda values, system: None))
    elif failure.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Free-slip viscosity capture requires collectStepDecisions')
    elif bool(failure):
        raise ValueError(message)


def computeWallViscosity(state, config, schemeConfig, wall=None, *, perBody=False, approachOnly=None, support=None, returnParts=False):
    """Integrate the mirrored wall velocity without evaluating wall pressure.

    Free slip preserves tangential relative velocity and reverses its normal
    component. No slip reverses both. The existing analytic wall Laplacian
    integrates this local mirror closure, with the shared pair coefficient.
    ``returnParts`` returns ``(total, per_body)`` from this evaluation, retaining
    the sequential body sum and the same live graph for both consumers. It is
    mutually exclusive with ``perBody``; neither result is cached on the wall.
    """
    if hasattr(schemeConfig, 'fluxbridgeDomain'):
        from .fluxbridgeDevice import resolveFluxBridgeWall
        if wall is None: wall = resolveFluxBridgeWall(state, config, schemeConfig)
        if approachOnly is None: approachOnly = schemeConfig.diffusionParams.approachOnly
        return wall.viscosity(state, approachOnly, perBody=perBody, returnParts=returnParts)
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
        from .fluxbridgeDensity import laplacianIntegral
        integrals = laplacianIntegral(provider, state, config.kernel, support)
        if integrals is None:
            integrals = provider.aggregate(state, support, config.kernel, laplacian=True)
            kinematics = provider.scene.kinematics(state.positions.double())
        else:
            kinematics = integrals.adj._kinematics
        packing = float(getattr(schemeConfig, 'analyticWallMass', 1.0))
    else:
        support, integrals, kinematics, packing = wall.support, wall.agg, wall.kin, wall.wm
    if approachOnly is None:
        approachOnly = schemeConfig.diffusionParams.approachOnly
    physicalLap = getattr(integrals, '_fluxbridgePhysicalLap', False)
    activity = getattr(integrals, '_fluxbridgeLaplacianActivity', None)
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
            lapScale = scalar(1.) if physicalLap else scalar(lap_factor(1., family)) / h.square()
            factor = scalar(factor)
            if schemeConfig.diffusionParams.inviscid:
                factor = factor * h
        else:
            lapScale = scalar(1. if physicalLap else lap_factor(support, family))
        if tensorSupport or isinstance(packing, torch.Tensor):
            viscosity = scalar(factor) * scalar(.125)
            packing = scalar(packing)
            coefficient = scalar(-2) * viscosity * packing
        else:
            # Fixed configuration work is prepared once, as in the reference.
            # Live tensor controls take the differentiable FP32 branch above.
            viscosity = factor / 8
            coefficient = scalar(-2 * viscosity * packing)
        # Scaling is part of the native stage; the Torch path applies it below.
    else:
        lapScale = 1. if physicalLap else lap_factor(support, family)
        viscosity = factor / 8
    rawLap = integrals.out['lap']
    from ...native import backend
    native = (backend() == 'native' and wall is not None and velocity.is_cuda
              and dtype in (torch.float32, torch.float64)
              and state.kinds.dtype == torch.int32 and state.kinds.device == velocity.device
              and len(bodies) > 0 and all(body.kind != BCType.extended for body in bodies)
              and all(t.dtype == dtype and t.device == velocity.device for t in
                      (state.velocities, state.densities, rawLap, kinematics.velocity))
              and all(t.stride(-1) == 1 for t in (velocity, kinematics.velocity)))
    normalData = {}
    if native:
        # Pass producer-owned normal views directly: no zero normal buffers or
        # normal/coverage stack. Non-free-slip slots are unused tensor aliases.
        coveredAll = deviceConstant((True,), torch.bool, velocity.device).expand(len(velocity))
        normals, coverage = [], []
        for bi, body in enumerate(bodies):
            if body.kind == BCType.freeSlip:
                _, normal, covered = provider.signed_distance(state.positions, body=bi)
                normalData[bi] = (normal, covered)
                if physicalLap:
                    _checkCoverage((~covered & (activity[bi] != 0)).any())
            else:
                normal, covered = velocity, coveredAll
            normals.append(normal); coverage.append(covered)
        native = all(t.dtype == dtype and t.device == velocity.device and t.stride(-1) == 1 for t in normals)
        if native:
            def typed(value):
                return value.to(velocity) if isinstance(value, torch.Tensor) else deviceConstant((value,), dtype, velocity.device)[0]
            c = coefficient if coefficient is not None else (-2 * viscosity * packing)
            policy = deviceConstant(tuple((1 if b.kind == BCType.freeSlip else 0) | (2 if b.kind == BCType.zeros else 0) for b in bodies), torch.int32, velocity.device)
            from .mirrorStage import mirrorStage
            total, bodyParts, failure = mirrorStage(velocity, kinematics.velocity, rawLap,
                state.densities, typed(c), typed(lapScale), state.kinds, policy,
                normals, coverage, approachOnly=approachOnly)
            if not physicalLap and any(b.kind == BCType.freeSlip for b in bodies):
                _checkCoverage(failure)
            return (total, bodyParts) if returnParts else (bodyParts if perBody else total)
    # Protected mixed storage keeps the raw-channel guard before any narrowing.
    laplacian = lapScale * (rawLap.to(dtype) if single or tensorSupport else rawLap)
    acceleration = torch.zeros_like(velocity)
    parts = []
    for bi, body in enumerate(bodies):
        if body.kind == BCType.extended:
            raise NotImplementedError('Extended boundary velocity has no analytic viscosity closure')
        normal = torch.zeros_like(velocity)
        if body.kind == BCType.freeSlip:
            if bi in normalData:
                normal, covered = normalData[bi]
            else:
                _, normal, covered = provider.signed_distance(state.positions, body=bi)
            # Test coverage before a mixed tiny channel can round to FP32 zero.
            needsNormal = (activity[bi] != 0) if physicalLap else ((rawLap[bi] != 0) if single else (laplacian[bi] != 0))
            if bi not in normalData or not physicalLap:
                _checkCoverage((~covered & needsNormal).any())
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
