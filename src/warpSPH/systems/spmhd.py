"""Three physical components even on a line or plane. RK stages own B/rho and psi/c_h."""
from dataclasses import dataclass

import torch
from warpSPHIntegrators.state import BaseIntegrationSystem, integrated, reference_state, tagged
from warpSPHIntegrators.state.fields import update_component

from .baseState import BaseParticleState, BaseSystem, BaseSystemUpdate


@dataclass
class SPMHDState(BaseParticleState):
    internalEnergies: torch.Tensor = integrated('dudt', tags=('internalEnergy',))
    fieldOverDensity: torch.Tensor = integrated('dqdt', tags=('fieldOverDensity',))
    cleaning: torch.Tensor = integrated('dphidt', tags=('cleaning',))

    @property
    def magneticField(self):
        return self.densities[:, None] * self.fieldOverDensity


@dataclass
class SPMHDUpdate(BaseSystemUpdate):
    dudt: torch.Tensor = tagged(tags=('internalEnergy_derivative',))
    dqdt: torch.Tensor = tagged(tags=('fieldOverDensity_derivative',))
    dphidt: torch.Tensor = tagged(tags=('cleaning_derivative',))


@dataclass
class SPMHDSystem(BaseSystem):
    state: SPMHDState = reference_state(tags=('physics_state',))

    def initializeNewState(self, *args, **kwargs):
        return type(self)(state=self.state.initializeNewState(), adjacency=self.adjacency,
                          domain=self.domain, t=self.t)

    def apply_quantity_update(self, update, spec, **kwargs):
        for tag in ('internalEnergy', 'fieldOverDensity', 'cleaning'):
            update_component(self, update, spec, tag, tag + '_derivative')
        return self

    def finalize(self, initialState, dt, returnValues, updateValues, weights=(), *args, **kwargs):
        # Never use the last predictor's density for accepted-state B or energy.
        from ..modules.spmhd import refreshDensity
        self.adjacency = returnValues[-1][0]
        model = kwargs.get('schemeConfig')
        refreshDensity(self, kwargs['config'], volumeDensity=model.volumeDensity if model is not None else None,
                       volumeExponent=model.volumeExponent if model is not None else 1.)
        return BaseIntegrationSystem.finalize(self, initialState, dt, returnValues,
                                              updateValues, weights, *args, **kwargs)
