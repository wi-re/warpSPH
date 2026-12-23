"""State for Price & Monaghan (2004), Paper I, shock tubes."""

from dataclasses import dataclass

import torch
import warp as wp
from warpSPHCore import AdjacencyList, DomainDescription, SupportScheme, buildVerletList

from ..configurations.compute import neighborSearchOptions
from .baseState import BaseParticleState


GAMMA = 2.
MU = 1.
K_MIN = 0.05


@dataclass
class PM04State(BaseParticleState):
    """One spatial coordinate and three physical velocity/field components."""
    specificTotalEnergies: torch.Tensor
    magneticField: torch.Tensor
    dissipation: torch.Tensor
    fixed: torch.Tensor
    gamma: float = GAMMA
    dissipationFloor: float = K_MIN
    constantDissipation: bool = False


@dataclass(frozen=True)
class PM04Update:
    dxdt: torch.Tensor
    dvdt: torch.Tensor
    drhodt: torch.Tensor
    dedt: torch.Tensor
    dBdt: torch.Tensor
    dsupportdt: torch.Tensor
    dKdt: torch.Tensor
    tensileWorkRate: torch.Tensor


@dataclass
class PM04System:
    state: PM04State
    domain: DomainDescription
    adjacency: AdjacencyList | None = None
    t: float | torch.Tensor = 0.
    midpointDerivative: PM04Update | None = None


def thermalEnergy(state):
    """Recover specific thermal energy from the conserved-energy variable."""
    speedSquared = state.velocities.square().sum(dim=1)
    alfvenSquared = state.magneticField.square().sum(dim=1) / (MU * state.densities)
    return state.specificTotalEnergies - 0.5 * (speedSquared + alfvenSquared)


def pm04Adjacency(state, config, previous=None):
    """Cover either compact support for the side-averaged kernel in (26)–(27)."""
    if previous is None:
        wp.init()
    return buildVerletList(state, config.domain, config.verletScale, SupportScheme.KernelMeanSymmetric,
                           previous, **neighborSearchOptions(config))
