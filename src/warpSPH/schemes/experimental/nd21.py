"""NDSPMHD v2.1's release leapfrog corrector and 1D shock boundaries."""
from dataclasses import fields, replace

import torch

from ...modules.timestep.nd21 import nextTimestep
from ...systems.nd21 import ND21State, ND21System


_FIXED_PRIMITIVES = ('m', 'rho', 'h', 'bx', 'by', 'bz', 'en', 'alpha', 'alphaB', 'omega')
_PREDICTED_FIXED = ('vx', 'vy', 'vz', 'bx', 'by', 'bz', 'en', 'alpha', 'alphaB', 'h')
_RATE_FIELDS = ('dvx', 'dvy', 'dvz', 'dbx', 'dby', 'dbz', 'den', 'dalpha', 'dalphaB', 'drho', 'dh')


def _fixedSource(state):
    labels = torch.arange(state.x.numel(), device=state.x.device)
    return torch.where(state.fixed & (state.fixedParent >= 0), state.fixedParent, labels)


def _fixedPrimitives(state, source):
    # conservative2primitive/copy_particle copies from ireal, except x and v.
    return replace(state, **{name: getattr(state, name)[source] for name in _FIXED_PRIMITIVES})


def _fixedOutput(state, rates, source):
    state = _fixedPrimitives(state, source)
    copiedRates = {name: getattr(rates, name)[source] for name in _RATE_FIELDS}
    return state, rates._replace(**copiedRates)


def _holdFixed(state, initial, names):
    return replace(state, **{name: torch.where(initial.fixed, getattr(initial, name), getattr(state, name))
                             for name in names})


def _derivatives(state, config):
    from ...modules.spmhd.nd21 import nd21Rates
    from ...modules.spmhd.nd21_density import nd21Density

    density = nd21Density(state, config)
    state, withGhosts = density.state, density.withGhosts
    if not config.reflecting:
        state = _fixedPrimitives(state, _fixedSource(state))
        withGhosts = state
    rates = nd21Rates(withGhosts, density.pairs, config=config, nReal=len(state.x),
                      drho=density.drho, dh=density.dh)
    return state, rates


def initializeND21(state, config):
    """Evaluate the initial derivatives and leave the first loop step at dt=0."""
    size = state.x.numel()
    if size == 0:
        raise ValueError('NDSPMHD v2.1 requires a nonempty particle state')
    for field in fields(ND21State):
        value = getattr(state, field.name)
        dtype = {'fixed': torch.bool, 'fixedParent': torch.long}.get(field.name, torch.float64)
        if value.shape != (size,) or value.device.type != 'cpu' or value.dtype != dtype:
            raise ValueError(f'NDSPMHD v2.1 field {field.name} must be a CPU {dtype} vector of length {size}')
    # primitive2conservative does its first density solve before invoking
    # derivs. The sampler supplies the result of that first solve here.
    state, rates = _derivatives(state, config)
    if not config.reflecting:
        state, rates = _fixedOutput(state, rates, _fixedSource(state))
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
    driftVx, driftForce = initial.vx, previous.dvx
    if not config.reflecting:
        source = _fixedSource(initial)
        driftVx, driftForce = driftVx[source], driftForce[source]
    predictor = replace(initial,
                        x=initial.x + dt * driftVx + halfDt * dt * driftForce,
                        vx=initial.vx + dt * previous.dvx,
                        vy=initial.vy + dt * previous.dvy,
                        vz=initial.vz + dt * previous.dvz,
                        bx=initial.bx + dt * previous.dbx,
                        by=initial.by + dt * previous.dby,
                        bz=initial.bz + dt * previous.dbz,
                        en=initial.en + dt * previous.den,
                        alpha=(initial.alpha + dt * previous.dalpha).clamp_max(1.),
                        alphaB=(initial.alphaB + dt * previous.dalphaB).clamp_max(1.),
                        h=initial.h + dt * previous.dh)
    initialVx = initial.vx
    if config.reflecting:
        # boundary updates the saved initial normal velocity on reflection.
        # The old derivative was already saved by leapfrog.
        predictor, crossed = _reflect(predictor, config)
        initialVx = torch.where(crossed, predictor.vx, initial.vx)
    else:
        predictor = _holdFixed(predictor, initial, _PREDICTED_FIXED)
    predictor, rates = _derivatives(predictor, config)

    # Positions and the summation density stay at the predicted values.
    # With ihvar=2 h is corrected using the two density-loop derivatives.
    # With ihvar=3 the release keeps the density iterator's predictor h.
    h = initial.h + halfDt * (previous.dh + rates.dh) if config.ihvar == 2 else predictor.h
    accepted = replace(predictor,
                       vx=initialVx + halfDt * (previous.dvx + rates.dvx),
                       vy=initial.vy + halfDt * (previous.dvy + rates.dvy),
                       vz=initial.vz + halfDt * (previous.dvz + rates.dvz),
                       bx=initial.bx + halfDt * (previous.dbx + rates.dbx),
                       by=initial.by + halfDt * (previous.dby + rates.dby),
                       bz=initial.bz + halfDt * (previous.dbz + rates.dbz),
                       en=initial.en + halfDt * (previous.den + rates.den),
                       alpha=(initial.alpha + halfDt * (previous.dalpha + rates.dalpha)).clamp_max(1.),
                       alphaB=(initial.alphaB + halfDt * (previous.dalphaB + rates.dalphaB)).clamp_max(1.),
                       h=h)
    if config.reflecting:
        accepted, correctedCrossing = _reflect(accepted, config)
        # boundary clears the stored normal acceleration on reflection.
        rates = rates._replace(dvx=torch.where(correctedCrossing, 0., rates.dvx))
    else:
        accepted = _holdFixed(accepted, initial, (*_PREDICTED_FIXED, 'rho'))
    if not torch.all(accepted.h > 0):
        raise ValueError('NDSPMHD leapfrog produced a non-positive smoothing length')

    time = system.t + dt
    step = system.step + 1
    nextDt, outputIndex, outputDue, finished = nextTimestep(rates, config, time, step, system.outputIndex)
    if outputDue and not config.reflecting:
        # Native output calls conservative2primitive, mutating the accepted
        # fixed rows and rates before the next iteration starts.
        accepted, rates = _fixedOutput(accepted, rates, source)
    return ND21System(accepted, rates, time, nextDt, dt, step, outputIndex, outputDue, finished)
