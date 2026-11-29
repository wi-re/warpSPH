"""Uniform acceleration applied to fluid momentum, independent of gravity."""
from typing import Any

import torch

from ...utils.syncFree import deviceConstant

__all__ = ['computeBodyForce', 'bodyForceVector']


def bodyForceVector(schemeConfig: Any):
    """`schemeConfig.bodyForce` as a tuple of floats, or None when it is absent or zero."""
    f = getattr(schemeConfig, 'bodyForce', None)
    if f is None:
        return None
    f = tuple(float(c) for c in f)
    return f if any(c != 0.0 for c in f) else None


def computeBodyForce(currentState: Any, schemeConfig: Any) -> torch.Tensor:
    """The body force as an acceleration [N, dim] on the fluid rows (zeros elsewhere, and everywhere without a body force)."""
    out = torch.zeros_like(currentState.velocities)
    f = bodyForceVector(schemeConfig)
    if f is None:
        return out
    vec = deviceConstant(f[:out.shape[1]], out.dtype, out.device)
    return torch.where((currentState.kinds == 0).unsqueeze(-1), vec.expand_as(out), out)
