"""Saved-field diagnostics shared by matrix and AV reports; no benchmark imports."""
import numpy as np
import torch
from typing import Dict


def _greshoExact(r: np.ndarray) -> np.ndarray:
    return np.where(r < 0.2, 5 * r, np.where(r < 0.4, 2 - 5 * r, 0.0))


def _khMode(ctx, state) -> Dict[str, float]:
    """McNally et al. (2012) Eq. (6)-(8) transverse-velocity mode amplitude."""
    st = state.state
    k = float(ctx.param('freq')) * np.pi
    x, y = st.positions[:, 0], st.positions[:, 1]
    vy = st.velocities[:, 1]
    yy = torch.where(y < 0.5, y, 1.0 - y)
    d = torch.exp(-k * (yy - 0.25).abs())
    s = (vy * torch.sin(k * x) * d).sum()
    c = (vy * torch.cos(k * x) * d).sum()
    return {'khAmplitude': (2.0 * torch.sqrt(s * s + c * c) / d.sum()).item()}
