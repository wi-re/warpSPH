"""Resolve static IISPH boundary inputs before timestep evaluation."""

import torch


def initializeIISPHBoundaries(state, schemeConfig):
    """Validate the IISPH policy and return the fixed common support.

    Sampled particle walls are the only boundary representation.
    """
    policy = schemeConfig.iisph
    policy.validate()
    bodies = getattr(schemeConfig, 'rigidBodies', ())
    if any(getattr(body, 'dynamic', False) or bool((body.linearVelocity != 0).any())
           or bool(body.angularVelocity != 0) for body in bodies):
        raise NotImplementedError('IISPH supports static bodies only')
    support = float(state.supports[0])
    if not bool((torch.isfinite(state.supports) & (state.supports == support) & (state.supports > 0)).all()):
        raise NotImplementedError('IISPH requires fixed common support')
    return support
