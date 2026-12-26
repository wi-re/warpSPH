"""Persistent state and derivative storage for the experimental Warp SPMHD solver."""

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import torch
from warpSPHIntegrators.state import (
    BaseIntegrationSystem, StageResult, constant, copied, ephemeral, explicit_step, integrated, reference_state, tagged,
)
from warpSPHIntegrators.state.fields import integrated_field_names, update_component

from ..modules.spmhd.boundaries import fixedDrift, holdFixed, periodicPositions, reflectState
from ..modules.eos.idealGas import idealGasPressure
from .baseState import BaseParticleState, BaseSystem, BaseSystemUpdate

if TYPE_CHECKING:
    from ..configurations.spmhd import SPMHDConfig
    from ..initializers.spmhd import SPMHDWorkspace


@dataclass
class SPMHDState(BaseParticleState):
    """B or B/rho in field, with three components in all dimensions."""

    supports: torch.Tensor = copied(tags=('particle_support',))
    densities: torch.Tensor = copied(tags=('particle_density',))
    internalEnergies: torch.Tensor = integrated('dudt', tags=('internalEnergy',))
    field: torch.Tensor = integrated('dbdt', tags=('magneticField',))
    cleaning: torch.Tensor = integrated('dphidt', tags=('cleaning',))
    viscosity: torch.Tensor = integrated('dalphadt', tags=('viscosity',))
    resistivity: torch.Tensor = integrated('dalphaBdt', tags=('resistivity',))
    smoothingLengths: torch.Tensor = integrated('dhdt', tags=('smoothingLength',))
    omega: torch.Tensor = copied(tags=('omega',))
    fixedParent: torch.Tensor | None = constant(default=None, tags=('fixed_parent',))
    reflected: torch.Tensor | None = ephemeral(default=None)
    conductivity: torch.Tensor | None = integrated('dalphaUdt', default=None, tags=('conductivity',))

    def initializeNewState(self, *, borrowStageFields=False, **kwargs):
        if not borrowStageFields:
            state = super().initializeNewState(**kwargs)
            # A caller can evaluate a standard isolated stage directly.
            state.supports = self.supports.clone()
            state.densities = self.densities.clone()
            state.omega = self.omega.clone()
            return state
        # A leapfrog stage borrows read-only input arrays. The shared tagged
        # updates replace each integrated tensor they advance. preprocess()
        # acquires separate buffers for any in-place RHS or boundary writes.
        return replace(self, supports=None, densities=None, omega=None, reflected=None)

    def magneticField(self, config):
        return self.field * self.densities[:, None] if config.imhd == 1 else self.field

    def pressure(self, config):
        return idealGasPressure(self.densities, self.internalEnergies, config.gamma)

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
    driftAcceleration: torch.Tensor | None = None
    viscosityTarget: torch.Tensor | None = None
    dalphaUdt: torch.Tensor | None = tagged(default=None, tags=('conductivity_derivative',))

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
                   cleaningEnergy=row(rho.shape), cleaningDamping=row(rho.shape), rateReduction=row(2),
                   viscosityTarget=row(rho.shape) if x.shape[1] == 3 else None,
                   dalphaUdt=row(rho.shape) if getattr(state, 'conductivity', None) is not None else None)


# Irrelevant to the retained derivative: scratch used by the rate operator and
# the projected acceleration attached to the prior stage for the position map.
_RETAINED_RATES = tuple(f.name for f in fields(SPMHDUpdate)
                        if f.name not in ('rateReduction', 'driftAcceleration'))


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

    schemeConfig: 'SPMHDConfig | None' = None
    ghostViscosity: torch.Tensor | None = None

    def plotRates(self):
        """Freeze the retained divergence before the next in-place graph replay."""
        return replace(self.rates, divergence=self.rates.divergence.clone())

    def stepObservation(self):
        """Read the packed device clock, safety status and progress metrics once."""
        from ..modules.timestep.spmhd import DECISION_FIELDS
        return dict(zip(DECISION_FIELDS, self.decision.detach().cpu().tolist(), strict=True))

    def priorStep(self, config):
        """Reuse the release endpoint rates with the accepted drift velocity."""
        velocity = self.state.velocities[:, :config.dim]
        acceleration = self.rates.dvdt[:, :config.dim]
        if config.hasFixed:
            velocity, acceleration = fixedDrift(self.state, velocity, acceleration)
        return StageResult(update=replace(self.rates, dxdt=velocity, driftAcceleration=acceleration), aux=())

    def initializeNewState(self, *, schemeConfig, borrowStageFields=False, **kwargs):
        state = self.state.initializeNewState(borrowStageFields=borrowStageFields)
        return replace(self, state=state, schemeConfig=schemeConfig)

    def apply_position_update(self, update, spec, **kwargs):
        # The shared position helper needs acceleration with the same dimension
        # as x. MHD still integrates three velocity components.
        velocity = update.dxdt
        config = self.schemeConfig
        if config is not None and config.phantom and spec.update_velocity_dt is not None:
            # Phantom v1.0 step_leapfrog.F90 rounds the half kick into v
            # before step_extern_sph drifts x with that velocity.
            velocity = velocity + (0.5 * spec.derivative_dt) * update.driftAcceleration
            spec = replace(spec, update_velocity_dt=None)
        projected = BaseSystemUpdate(velocity, update.driftAcceleration)
        return super().apply_position_update(projected, spec, **kwargs)

    def apply_quantity_update(self, update, spec, **kwargs):
        config = self.schemeConfig
        update_component(self, update, spec, 'magneticField', 'magneticField_derivative')
        update_component(self, update, spec, 'internalEnergy', 'internalEnergy_derivative')
        if config.ihvar == 2 or not isinstance(update, list):
            update_component(self, update, spec, 'smoothingLength', 'smoothingLength_derivative')
        if config.iavlim and not config.phantom:
            update_component(self, update, spec, 'viscosity', 'viscosity_derivative')
            self.state.viscosity.clamp_max_(1.)
        if config.iavlimu:
            update_component(self, update, spec, 'conductivity', 'conductivity_derivative')
            self.state.conductivity.clamp_max_(1.)
        if config.iavlimB:
            update_component(self, update, spec, 'resistivity', 'resistivity_derivative')
            self.state.resistivity.clamp_max_(1.)
        if config.idivbzero == 2 or config.cleanSigma is not None:
            update_component(self, update, spec, 'cleaning', 'cleaning_derivative')
        return self

    def preprocess(self, initialSystem, dt, *, schemeConfig, **kwargs):
        # The synchronized driver already drifted x. Its RHS receives a half
        # kick as dt; the release evaluates velocities and quantities at their
        # full-step Euler prediction before summation and the endpoint RHS.
        prediction = explicit_step(2. * dt)
        self.apply_velocity_update(initialSystem.rates, prediction)
        self.apply_quantity_update(initialSystem.rates, prediction)
        source = initialSystem.state
        if schemeConfig.fixedX:
            # Preserve the coefficient that Fortran's periodic ghost receives
            # before the direct fixed particles copy their predicted parents.
            self.ghostViscosity = source.viscosity
        # The resident solver writes every support at the start of the sweep.
        # Preserve input rho and Omega for any rows that a failed sweep never reaches.
        if self.state.supports is None:
            self.state.supports = torch.empty_like(source.supports)
            self.state.densities = source.densities.clone()
            self.state.omega = source.omega.clone()
        if schemeConfig.phantom:
            from ..modules.spmhd.viscosity import predictViscosity
            self.state.viscosity = predictViscosity(self.state, initialSystem.rates.viscosityTarget,
                                                    initialSystem.dt, schemeConfig)
        if schemeConfig.dim >= 2:
            self.state.positions = periodicPositions(self.state, self.domain)
        elif schemeConfig.reflecting:
            self.state.reflected = reflectState(self.state, self.domain)
        if schemeConfig.hasFixed:
            # launchFixed copies mass into stage boundary rows as well.
            if self.state.masses is source.masses:
                self.state.masses = source.masses.clone()
            holdFixed(self.state, source)
        return self

    def finalize(self, initialState, dt, returnValues, updateValues, weights=(), *, schemeConfig, **kwargs):
        # The shared finalizeSystem has already carried stage supports, rho
        # and Omega over by their copied tags. BaseSystem.finalize would
        # duplicate those data copies.
        self.adjacency, stage = returnValues[-1][:2]
        self.state.positions = stage.positions
        if schemeConfig.phantom:
            self.state.viscosity = stage.viscosity
        if schemeConfig.ihvar == 3:
            self.state.smoothingLengths = stage.smoothingLengths
        if schemeConfig.reflecting:
            # At a crossing the release replaces the saved initial normal
            # velocity with the reflected Euler prediction.
            seedChange = stage.velocities[:, 0] - initialState.state.velocities[:, 0]
            self.state.velocities[:, 0].add_(torch.where(stage.reflected, seedChange, 0.))
            crossed = reflectState(self.state, self.domain)
            updateValues[-1].dvdt[:, 0].masked_fill_(crossed, 0.)
        elif schemeConfig.hasFixed:
            holdFixed(self.state, initialState.state, density=True)
        if schemeConfig.ihvar == 2 or schemeConfig.hasFixed:
            self.state.supports = schemeConfig.radius * self.state.smoothingLengths
        return BaseIntegrationSystem.finalize(self, initialState, dt, returnValues,
                                              updateValues, weights, schemeConfig=schemeConfig, **kwargs)

    def accept(self, result):
        """Publish the shared driver's accepted state and final RHS in fixed storage."""
        state = result.state.state
        rates = result.stages[-1].update
        names = (*integrated_field_names(self), 'supports', 'densities', 'omega')
        copies = [(getattr(self.state, key), getattr(state, key)) for key in names
                  if getattr(self.state, key) is not getattr(state, key)]
        if copies:
            destinations, sources = zip(*copies, strict=True)
            torch._foreach_copy_(destinations, sources)
        retained = [(getattr(self.rates, key), getattr(rates, key)) for key in _RETAINED_RATES
                    if getattr(self.rates, key) is not None]
        destinations, sources = zip(*retained, strict=True)
        torch._foreach_copy_(destinations, sources)
        return self
