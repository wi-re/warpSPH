"""CFL for fixed-support, periodic SPMHD."""
import torch

from ..eos import idealGasEOS
from ..spmhd import fastBound
from ..spmhd.dissipation import shockDampingRate


def timestepLimit(state, config, model, *, adjacency=None):
    """Wave, cleaning and shock limits. Shock terms use the accepted-state adjacency."""
    _, _, pressure, sound = idealGasEOS(None, state.internalEnergies, None, state.densities, model.gamma)
    speed = fastBound(state, sound, model.mu)
    h = state.supports / 2  # cubic spline compact radius = 2h
    rate = (speed + state.velocities.norm(dim=1)) / h
    if model.cleaningSigma is not None:
        rate = torch.maximum(rate, model.cleaningSigma * speed / h)
    if model.alphaViscosity or model.alphaResistivity or model.alphaConductivity:
        rate = torch.maximum(rate, shockDampingRate(state, config, model, adjacency, speed, pressure=pressure))
    return config.cflFactor / rate.amax()
