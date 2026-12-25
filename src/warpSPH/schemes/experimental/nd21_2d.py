"""NDSPMHD v2.1's leapfrog for the periodic 2.5D release cases."""
from dataclasses import fields, replace
import math

import torch

from ...modules.timestep.nd21 import nextTimestep
from ...systems.nd21_2d import ND21State2D, ND21System2D


def _wrap(x, config):
    # Match boundaryND: both box endpoints are legal, and the usual periodic
    # crossing uses one box shift with the same operation order.
    lo, hi = x.new_tensor(config.xmin), x.new_tensor(config.xmax)
    return torch.where(x > hi, lo + x - hi, torch.where(x < lo, hi - (lo - x), x))


def _derivatives(state, config):
    from ...modules.spmhd.nd21_2d import nd21Rates2D
    from ...modules.spmhd.nd21_2d_density import nd21Density2D

    density = nd21Density2D(replace(state, x=_wrap(state.x, config)), config)
    rates = nd21Rates2D(density.state, density.pairs, config=config, drho=density.drho, dh=density.dh)
    return density.state, rates


def initializeND21(state, config):
    """Evaluate startup rates after the sampler's primitive-to-conservative solve."""
    size = len(state.x)
    if size == 0:
        raise ValueError('NDSPMHD v2.1 requires a nonempty particle state')
    shapes = {'x': (size, 2), 'v': (size, 3), 'b': (size, 3)}
    for field in fields(ND21State2D):
        value = getattr(state, field.name)
        shape = shapes.get(field.name, (size,))
        if value.shape != shape or value.device.type != 'cpu' or value.dtype != torch.float64:
            raise ValueError(f'NDSPMHD 2D field {field.name} must be CPU float64 with shape {shape}')
    state, rates = _derivatives(state, config)
    return ND21System2D(state, rates)


def nd21Step(system, config):
    """Advance one native loop iteration and retain the new predictor rates."""
    initial, previous, dt = system.state, system.rates, system.dt
    halfDt = 0.5 * dt
    evolveScalar = config.idivbzero == 2 or config.cleanSigma is not None
    predict = replace(
        initial,
        x=initial.x + dt * initial.v[:, :2] + halfDt * dt * previous.dv[:, :2],
        v=initial.v + dt * previous.dv,
        b=initial.b + dt * previous.db,
        en=initial.en + dt * previous.den,
        alpha=(initial.alpha + dt * previous.dalpha).clamp_max(1.) if config.iavlim else initial.alpha,
        h=initial.h + dt * previous.dh,
        psi=initial.psi + dt * previous.dpsi if evolveScalar else initial.psi,
    )
    predict, rates = _derivatives(predict, config)

    # Summation rho stays at the predictor. ihvar=3 retains the predictor's
    # converged h, whereas ihvar=2 corrects h using the old and new rates.
    # The selected release leapfrog advances psi but does not apply gradPsi to B.
    accepted = replace(
        predict,
        x=_wrap(predict.x, config),
        v=initial.v + halfDt * (rates.dv + previous.dv),
        b=initial.b + halfDt * (rates.db + previous.db),
        en=initial.en + halfDt * (rates.den + previous.den),
        alpha=(initial.alpha + halfDt * (rates.dalpha + previous.dalpha)).clamp_max(1.)
        if config.iavlim else initial.alpha,
        h=initial.h + halfDt * (rates.dh + previous.dh) if config.ihvar == 2 else predict.h,
        psi=initial.psi + halfDt * (rates.dpsi + previous.dpsi)
        if evolveScalar else initial.psi,
    )
    if config.ihvar == 2 and not torch.all(accepted.h > 0.):
        raise ValueError('NDSPMHD leapfrog produced a non-positive smoothing length')

    time, step = system.t + dt, system.step + 1
    nextDt, outputIndex, outputDue, finished = nextTimestep(rates, config, time, step, system.outputIndex)
    if config.cleanSigma is not None:
        # Tricco, Price & Bate (2016): resolve the local cleaning wave and
        # preserve the release's Courant estimate for reporting.
        dtClean = float(rates.dtClean)
        if not math.isfinite(dtClean) or dtClean <= 0.:
            raise ValueError(f'Invalid constrained cleaning timestep {dtClean}')
        nextDt = min(nextDt, config.courantFactor * dtClean)
    return ND21System2D(accepted, rates, time, nextDt, dt, step, outputIndex, outputDue, finished)
