"""Midpoint history predictor–corrector for Paper I, eqs. (55)–(58)."""

from dataclasses import replace

import torch

from ...systems.pm04 import PM04Update, pm04Adjacency


def _derivative(state, config, adjacency):
    from ...modules.spmhd.pm04 import pm04Pairs

    rates, work = pm04Pairs(state, config, adjacency, returnTensileWork=True)
    density, acceleration, field, energy, dissipation, _ = rates
    # Eq. (25) with spatial dimension one and compact support R = 2h.
    support = -state.supports / state.densities * density
    # Boundary particles provide pair states but do not receive work.
    work = torch.where(state.fixed, 0., work)
    return PM04Update(state.velocities[:, :1], acceleration, density, energy, field, support, dissipation, work)


def _update(state, derivative, halfDt, *, correct=False):
    def advance(initial, rate):
        predicted = initial + halfDt * rate
        if correct:
            predicted = 2 * predicted - initial
        fixed = state.fixed[:, None] if initial.ndim == 2 else state.fixed
        return torch.where(fixed, initial, predicted)

    # Eq. (56) advances only the two transverse field components.
    field = torch.cat((state.magneticField[:, :1],
                       advance(state.magneticField[:, 1:], derivative.dBdt[:, 1:])), dim=1)
    return replace(state,
                   positions=advance(state.positions, derivative.dxdt),
                   velocities=advance(state.velocities, derivative.dvdt),
                   densities=advance(state.densities, derivative.drhodt),
                   specificTotalEnergies=advance(state.specificTotalEnergies, derivative.dedt),
                   magneticField=field,
                   supports=advance(state.supports, derivative.dsupportdt),
                   dissipation=advance(state.dissipation, derivative.dKdt))


def pm04Step(system, dt, config):
    """Advance with one fresh midpoint derivative, plus a first-step bootstrap."""
    initial = system.state
    adjacency = system.adjacency
    previous = system.midpointDerivative
    if previous is None:
        # Paper I does not specify how to supply the first stored derivative.
        if adjacency is None:
            adjacency = pm04Adjacency(initial, config)
        previous = _derivative(initial, config, adjacency)
    halfDt = 0.5 * dt
    midpoint = _update(initial, previous, halfDt)
    midpointAdjacency = pm04Adjacency(midpoint, config, adjacency)
    derivative = _derivative(midpoint, config, midpointAdjacency)
    accepted = _update(initial, derivative, halfDt, correct=True)
    acceptedAdjacency = pm04Adjacency(accepted, config, midpointAdjacency)
    return replace(system, state=accepted, adjacency=acceptedAdjacency, t=system.t + dt,
                   midpointDerivative=derivative)
