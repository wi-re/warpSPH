"""Phantom v1.0 predictor-only update of the Cullen–Dehnen coefficient."""
import torch
import warp as wp
from warpSPHCore import castTorchToWarpAsBuiltins, scalar_t

from ..eos._warp_ideal_gas import idealGasPressure, idealGasSoundSpeed


@wp.kernel(enable_backward=False)
def _predict(alpha: wp.array(dtype=scalar_t), target: wp.array(dtype=scalar_t),
             h: wp.array(dtype=scalar_t), u: wp.array(dtype=scalar_t), dt: wp.array(dtype=scalar_t),
             gamma: scalar_t, decay: scalar_t, updated: wp.array(dtype=scalar_t)):
    i = wp.tid()
    # At fixed u the ideal-gas sound speed is independent of density.
    one = scalar_t(1.)
    sound = idealGasSoundSpeed(one, idealGasPressure(one, u[i], gamma), gamma)
    rate = decay * sound / h[i]
    value = target[i]
    if alpha[i] >= value:
        value = (alpha[i] + dt[0]*value*rate) / (one + dt[0]*rate)
    # The release stores alphaind in real(kind=4), including double builds.
    updated[i] = scalar_t(wp.float32(value))


def predictViscosity(state, target, dt, config):
    result = torch.empty_like(state.viscosity)
    arrays = (state.viscosity, target, state.smoothingLengths, state.internalEnergies, dt)
    view = castTorchToWarpAsBuiltins
    wp.launch(_predict, dim=len(result), device=str(result.device),
              inputs=[*map(view, arrays), config.gamma, config.avdecayconst, view(result)])
    return result
