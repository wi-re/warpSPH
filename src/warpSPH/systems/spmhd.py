"""Persistent state and derivative storage for the experimental Warp SPMHD solver."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from warpSPHIntegrators.state import constant, integrated, reference_state, tagged

from .baseState import BaseParticleState, BaseSystem, BaseSystemUpdate

if TYPE_CHECKING:
    from ..schemes.experimental.spmhd import SPMHDWorkspace


@dataclass
class SPMHDState(BaseParticleState):
    """B or B/rho in field, with three components on a line or plane."""

    internalEnergies: torch.Tensor = integrated('dudt', tags=('internalEnergy',))
    field: torch.Tensor = integrated('dbdt', tags=('magneticField',))
    cleaning: torch.Tensor = integrated('dphidt', tags=('cleaning',))
    viscosity: torch.Tensor = integrated('dalphadt', tags=('viscosity',))
    resistivity: torch.Tensor = integrated('dalphaBdt', tags=('resistivity',))
    smoothingLengths: torch.Tensor = integrated('dhdt', tags=('smoothingLength',))
    omega: torch.Tensor = constant(tags=('omega',))
    fixedParent: torch.Tensor | None = constant(default=None, tags=('fixed_parent',))

    def magneticField(self, config):
        return self.field * self.densities[:, None] if config.imhd == 1 else self.field

    def pressure(self, config):
        return (config.gamma - 1.) * self.internalEnergies * self.densities

    def totalSpecificEnergy(self, config):
        kinetic = 0.5 * self.velocities.square().sum(dim=1)
        magnetic = 0.5 * self.magneticField(config).square().sum(dim=1) / self.densities
        return self.internalEnergies + kinetic + magnetic


@dataclass
class SPMHDUpdate(BaseSystemUpdate):
    dbdt: torch.Tensor = tagged(tags=('magneticField_derivative',))
    dudt: torch.Tensor = tagged(tags=('internalEnergy_derivative',))
    dalphadt: torch.Tensor = tagged(tags=('viscosity_derivative',))
    dalphaBdt: torch.Tensor = tagged(tags=('resistivity_derivative',))
    dphidt: torch.Tensor = tagged(tags=('cleaning_derivative',))
    drhodt: torch.Tensor = tagged(tags=('particle_density_derivative',))
    dhdt: torch.Tensor = tagged(tags=('smoothingLength_derivative',))
    dtCourant: torch.Tensor
    dtForce: torch.Tensor
    dtAV: torch.Tensor
    dtClean: torch.Tensor
    divergence: torch.Tensor
    cleaningGradient: torch.Tensor
    symmetricDivergence: torch.Tensor
    cleaningDivergence: torch.Tensor
    cleaningEnergy: torch.Tensor
    cleaningDamping: torch.Tensor
    rateReduction: torch.Tensor

    @classmethod
    def allocate(cls, state):
        x, v, rho = state.positions, state.velocities, state.densities
        row = rho.new_empty
        return cls(dxdt=torch.empty_like(x), dvdt=torch.empty_like(v), dbdt=torch.empty_like(v),
                   dudt=row(rho.shape), dalphadt=row(rho.shape), dalphaBdt=row(rho.shape),
                   dphidt=row(rho.shape), drhodt=row(rho.shape), dhdt=row(rho.shape),
                   dtCourant=row(rho.shape), dtForce=row(rho.shape), dtAV=row(rho.shape), dtClean=row(rho.shape),
                   divergence=row(rho.shape), cleaningGradient=torch.empty_like(v),
                   symmetricDivergence=row(rho.shape), cleaningDivergence=row(rho.shape),
                   cleaningEnergy=row(rho.shape), cleaningDamping=row(rho.shape), rateReduction=row(2))


@dataclass
class SPMHDSystem(BaseSystem):
    state: SPMHDState = reference_state(tags=('physics_state',))
    t: torch.Tensor | None = None
    dt: torch.Tensor | None = None
    lastDt: torch.Tensor | None = None
    step: torch.Tensor | None = None
    outputIndex: torch.Tensor | None = None
    outputDue: torch.Tensor | None = None
    finished: torch.Tensor | None = None
    running: torch.Tensor | None = None
    decision: torch.Tensor | None = None
    rates: SPMHDUpdate | None = None
    workspace: 'SPMHDWorkspace | None' = None
