"""CFL for fixed-support, periodic SPMHD."""
import torch

from ..eos import idealGasEOS
from ..spmhd import fastBound


def timestepLimit(state, config, model):
    """Smooth-flow bound, including cleaning transport and explicit damping."""
    sound = idealGasEOS(None, state.internalEnergies, None, state.densities, model.gamma)[3]
    speed = fastBound(state, sound, model.mu)
    h = state.supports / 2  # cubic spline compact radius = 2h
    rate = (speed + state.velocities.norm(dim=1)) / h
    if model.cleaningSigma is not None:
        rate = torch.maximum(rate, model.cleaningSigma * speed / h)
    return config.cflFactor / rate.amax()
