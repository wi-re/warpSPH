"""NDSPMHD v2.1 1D Brio–Wu driver with the release leapfrog corrector."""
from dataclasses import fields, replace

import torch

from ...modules.timestep.nd21 import nextTimestep
from ...systems.nd21 import ND21State, ND21System


def _derivatives(state, config):
    from ...modules.spmhd.nd21 import nd21Rates
    from ...modules.spmhd.nd21_density import nd21Density

    density = nd21Density(state, config)
    rates = nd21Rates(density.withGhosts, density.pairs, nReal=len(state.x),
                      drho=density.drho, dh=density.dh)
    return density.state, rates


def initializeND21(state, config):
    """Evaluate the initial derivatives and leave the first loop step at dt=0."""
    size = state.x.numel()
    if size == 0:
        raise ValueError('NDSPMHD v2.1 requires a nonempty particle state')
    for field in fields(ND21State):
        value = getattr(state, field.name)
        if value.shape != (size,) or value.device.type != 'cpu' or value.dtype != torch.float64:
            raise ValueError(f'NDSPMHD v2.1 field {field.name} must be a CPU FP64 vector of length {size}')
    # primitive2conservative does its first density solve before invoking
    # derivs. The sampler supplies the result of that first solve here.
    state, rates = _derivatives(state, config)
    return ND21System(state, rates)


def _reflect(state, config):
    x = state.x
    left = x < config.xmin
    right = x > config.xmax
    crossed = left | right
    reflected = torch.where(left, config.xmin + (config.xmin - x),
                            torch.where(right, config.xmax - (x - config.xmax), x))
    return replace(state, x=reflected, vx=torch.where(crossed, -state.vx, state.vx)), crossed


def nd21Step(system, config):
    """Advance one release loop iteration using its retained predictor rates."""
    initial, previous, dt = system.state, system.rates, system.dt
    halfDt = 0.5 * dt
    predictor = replace(initial,
                        x=initial.x + dt * initial.vx + halfDt * dt * previous.dvx,
                        vx=initial.vx + dt * previous.dvx,
                        vy=initial.vy + dt * previous.dvy,
                        bx=initial.bx + dt * previous.dbx,
                        by=initial.by + dt * previous.dby,
                        en=initial.en + dt * previous.den,
                        alpha=(initial.alpha + dt * previous.dalpha).clamp_max(1.),
                        h=initial.h + dt * previous.dh)
    # boundary updates the saved initial normal velocity if the predictor
    # reflects. The old derivative itself was already saved by leapfrog.
    predictor, crossed = _reflect(predictor, config)
    initialVx = torch.where(crossed, predictor.vx, initial.vx)
    predictor, rates = _derivatives(predictor, config)

    # Positions and the summation density stay at the predicted values.
    # h is corrected from the saved h and the two density-loop derivatives.
    accepted = replace(predictor,
                       vx=initialVx + halfDt * (previous.dvx + rates.dvx),
                       vy=initial.vy + halfDt * (previous.dvy + rates.dvy),
                       bx=initial.bx + halfDt * (previous.dbx + rates.dbx),
                       by=initial.by + halfDt * (previous.dby + rates.dby),
                       en=initial.en + halfDt * (previous.den + rates.den),
                       alpha=(initial.alpha + halfDt * (previous.dalpha + rates.dalpha)).clamp_max(1.),
                       h=initial.h + halfDt * (previous.dh + rates.dh))
    if not torch.all(accepted.h > 0):
        raise ValueError('NDSPMHD leapfrog produced a non-positive smoothing length')
    accepted, correctedCrossing = _reflect(accepted, config)
    # boundary clears the stored normal acceleration of crossed particles.
    rates = rates._replace(dvx=torch.where(correctedCrossing, 0., rates.dvx))
    time = system.t + dt
    step = system.step + 1
    nextDt, outputIndex, outputDue, finished = nextTimestep(rates, config, time, step, system.outputIndex)
    return ND21System(accepted, rates, time, nextDt, dt, step, outputIndex, outputDue, finished)
