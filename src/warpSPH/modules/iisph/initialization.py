"""Resolve static IISPH boundary inputs before timestep evaluation."""

from warpSPH.wallConfiguration import hasFluxBridgeWall

import torch
from ...boundary.provider import rejectLegacyProvider


def initializeIISPHBoundaries(state, schemeConfig):
    """Return host support, analytic provider and contact provider.

    Validation and automatic representation selection belong to setup. The
    returned providers are explicit inputs to geometry evaluation thereafter.
    """
    rejectLegacyProvider(schemeConfig)
    policy = schemeConfig.iisph
    policy.validate()
    if hasFluxBridgeWall(schemeConfig):
        if policy.boundaryRepresentation == 'particles':
            raise ValueError('FluxBridge polygon walls require analytic pressure geometry')
        # Fixed all-fluid layout/common support are the explicit case contract.
        # Live support stays on device; the canonical search validates it.
        policy.boundaryRepresentation = 'analytic'
        schemeConfig.fluxbridgeProjection = True
        if any(body.representation is not None for body in getattr(schemeConfig, 'rigidBodies', ())):
            from ...rigidBody.stages import initializeCoupledBodies
            initializeCoupledBodies(state, schemeConfig)
        return state.supports, None, None
    bodies = getattr(schemeConfig, 'rigidBodies', ())
    if any(bool((body.linearVelocity != 0).any()) or bool(body.angularVelocity != 0)
           or getattr(body, 'dynamic', False) for body in bodies):
        raise NotImplementedError('IISPH supports static bodies only')
    support = float(state.supports[0])
    if not bool((torch.isfinite(state.supports) & (state.supports == support) & (state.supports > 0)).all()):
        raise NotImplementedError('IISPH requires fixed common support')
    if policy.boundaryRepresentation == 'analytic':
        raise NotImplementedError('Analytic IISPH boundaries require canonical FluxBridge geometry; the provider backend is removed')
    sampled = bool((state.kinds == 1).any())
    if policy.boundaryPressure == 'contactShepard' and sampled:
        raise NotImplementedError('Contact Shepard geometry requires the canonical FluxBridge consumer')
    policy.boundaryRepresentation = 'particles'
    return support, None, None
