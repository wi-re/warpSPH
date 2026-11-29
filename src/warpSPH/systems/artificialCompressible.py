"""State/update/system triad for artificial-compressibility SPH
(`schemes/incompressible/artificialCompressible.py`, De Courcy et al. 2024; `ACSPH_PLAN.md`).

Two structural differences from `WeaklyCompressibleState`, and they are the
whole point of the scheme:

- **`pressures` is an integrated field** (`integrated('dpdt')`). ACSPH has no
  equation of state; the pressure obeys its own evolution equation
  `Dp/Dtau = -k1 rho div v + k2 D^p` (Eq. 23), driven to steady state in
  pseudo-time inside each real step.
- **`densities` is constant.** The scheme is density-invariant by construction:
  `rho == rho0` for all time, so `V_j = m_j/rho0` and the symmetric
  `(p_i + p_j)` pressure gradient is exactly the `sum m_j (p_i/rho_i^2 +
  p_j/rho_j^2) gradW` form (paper Sec. 3.1.2). Nothing integrates it.

Everything else -- free-surface fields, ghost bookkeeping, rigid bodies --
mirrors `WeaklyCompressibleState` so that `rigidBody.update.
updateBodyParticlesWCSPH` and the mDBC/surface-detection modules work on it
unchanged (they dispatch on `type(particleState)` and on attribute presence,
not on a scheme tag).

**The BDF2 history lives on the system, not the state** (`ACSPH_PLAN.md`
Sec. 4.1). `x^n, x^{n-1}, v^n, v^{n-1}` and the two previous real timesteps are
inputs to the real-time source term, not integrated quantities: putting them on
the state would make `initializeNewState` clone them at every integrator stage,
and they must be *frozen* across the whole step. `WeaklyCompressibleSystem`
already carries non-state data this way (`adjacency`, `t`, `domain`), so this
follows the established precedent. `rollHistory` is the single place they
advance; the first step has no `u^{n-1}` and falls back to BDF1, which
`bdfCoefficients` reports via its `order` return.
"""

from warpSPH.wallConfiguration import hasFluxBridgeWall

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
from warpSPHCore.profiling import record_function
from warpSPHCore import *
from .identity import ParticleIdentityState
from warpSPHIntegrators.state import BaseIntegrationSystem, BaseState, ComponentUpdateSpec, PositionUpdateSpec, constant, get_reference_state, integrated, reference_state, tagged
from warpSPHIntegrators.state.fields import update_component, update_position

from ..rigidBody.integrate import integrateRigidBody
from ..rigidBody.update import updateBodyParticlesWCSPH
from ..modules.shifting.wrapper import solveShifting

__all__ = ['ArtificialCompressibleState', 'ArtificialCompressibleSystemUpdate',
           'ArtificialCompressibleSystem', 'bdfCoefficients']


@dataclass
class ArtificialCompressibleState(ParticleIdentityState):
    positions: torch.Tensor = integrated('dxdt', tags=('position',))
    velocities: torch.Tensor = integrated('dvdt', tags=('velocity',))
    #: The scheme's third integrated field -- see the module docstring.
    pressures: torch.Tensor = integrated('dpdt', tags=('pressure',))

    supports: torch.Tensor = constant(tags=('particle_support',))
    masses: torch.Tensor = constant(tags=('particle_mass',))
    #: Invariant at `rho0`. Kept as a field (every operator reads it for the
    #: volume weight `m_j/rho_j`) but never integrated.
    densities: torch.Tensor = constant(tags=('particle_density',))

    kinds: torch.Tensor = constant(tags=('particle_kind',))
    materials: torch.Tensor = constant(tags=('particle_material',))
    UIDs: torch.Tensor = constant(tags=('particle_UID',))
    UIDcounter: int = constant(tags=('particle_UIDcounter',))

    soundspeeds: torch.Tensor = constant(tags=('soundSpeed',), default=None)
    surfaceIndicators: torch.Tensor = constant(tags=('surfaceIndicator',), default=None)
    surfaceNormals: torch.Tensor = constant(tags=('surfaceNormal',), default=None)
    surfaceLambdas: torch.Tensor = constant(tags=('surfaceLambda',), default=None)

    ghostIndices: torch.Tensor = constant(tags=('ghostIndices',), default=None)
    ghostOffsets: torch.Tensor = constant(tags=('ghostOffsets',), default=None)


@dataclass
class ArtificialCompressibleSystemUpdate:
    dxdt: torch.Tensor = tagged(tags=('position_derivative',))
    dvdt: torch.Tensor = tagged(tags=('velocity_derivative',))
    dpdt: torch.Tensor = tagged(tags=('pressure_derivative',))
    passive: Optional[torch.Tensor] = tagged(tags=('passive_derivative',), default=None)


def bdfCoefficients(dt: float, dtPrev: Optional[float]) -> Tuple[float, float, float, int]:
    """`(alpha_t, beta_t, gamma_t, order)` for the real-time source, De Courcy
    et al. 2024 Eq. (42):

        alpha_t = (2 dt^n + dt^{n-1}) / ((dt^n + dt^{n-1}) dt^n)
        beta_t  = -(dt^n + dt^{n-1}) / (dt^n dt^{n-1})
        gamma_t = dt^n / ((dt^n + dt^{n-1}) dt^{n-1})

    so that `Du/Dt ~ alpha_t u^{n+1} + beta_t u^n + gamma_t u^{n-1}`. At
    `dtPrev == dt` this is the familiar `(1.5, -2, 0.5)/dt`.

    `dtPrev is None` (the first step, which has no `u^{n-1}`) falls back to
    BDF1, `(1, -1, 0)/dt`, and reports `order = 1` so a caller can say so.
    """
    if dtPrev is None or dtPrev <= 0.0:
        return 1.0 / dt, -1.0 / dt, 0.0, 1
    alpha = (2.0 * dt + dtPrev) / ((dt + dtPrev) * dt)
    beta = -(dt + dtPrev) / (dt * dtPrev)
    gamma = dt / ((dt + dtPrev) * dtPrev)
    return alpha, beta, gamma, 2


@dataclass
class ArtificialCompressibleSystem(BaseIntegrationSystem):
    state: ArtificialCompressibleState = reference_state(tags=('physics_state',))
    adjacency: Optional[AdjacencyList] = None
    domain: Optional[DomainDescription] = None
    t: float = 0.0
    canonicalExport: bool = False

    #: BDF2 history: `u^n` (the state at the start of the current real step) and
    #: `u^{n-1}` (the step before). `None` until `rollHistory` has run; the
    #: step function treats a missing `u^{n-1}` as "first step, use BDF1".
    positionsPrev: Optional[torch.Tensor] = None
    velocitiesPrev: Optional[torch.Tensor] = None
    positionsPrev2: Optional[torch.Tensor] = None
    velocitiesPrev2: Optional[torch.Tensor] = None
    #: `dt^{n-1}`, needed for Eq. (42)'s variable-step coefficients.
    dtPrev: Optional[float] = None
    #: Precise real-step displacement and the low part of absolute position.
    #: These avoid both BDF cancellation and losing sub-ULP motion between steps.
    positionStep: Optional[torch.Tensor] = None
    positionLow: Optional[torch.Tensor] = None

    def initializeNewState(self, *args, verbose=False, **kwargs):
        state = get_reference_state(self)
        if verbose:   # self.t may be a device tensor: format it only when printing
            print(f'Initializing new state [t={self.t}]')
        # The history is carried by reference, deliberately: it is frozen input
        # to the step, not per-stage state, and cloning it at every integrator
        # stage would be pure waste. `rollHistory` is the only writer.
        return ArtificialCompressibleSystem(
            state=state.initializeNewState(), adjacency=self.adjacency,
            t=self.t, domain=self.domain, canonicalExport=self.canonicalExport,
            positionsPrev=self.positionsPrev, velocitiesPrev=self.velocitiesPrev,
            positionsPrev2=self.positionsPrev2, velocitiesPrev2=self.velocitiesPrev2,
            dtPrev=self.dtPrev, positionStep=self.positionStep, positionLow=self.positionLow)

    def rollHistory(self, dt: float):
        """`(x^{n-1}, v^{n-1}) <- (x^n, v^n) <- (x^{n+1}, v^{n+1})`, and
        `dt^{n-1} <- dt^n`. Call once per *real* step, after the dual-time
        solve has converged -- never inside it, and never per integrator
        stage."""
        self.positionsPrev2 = self.positionsPrev
        self.velocitiesPrev2 = self.velocitiesPrev
        self.positionsPrev = self.state.positions.detach().clone()
        self.velocitiesPrev = self.state.velocities.detach().clone()
        self.dtPrev = dt

    def bdfCoefficients(self, dt: float):
        """This system's `(alpha_t, beta_t, gamma_t, order)`. Degrades to BDF1
        while there is no `u^{n-1}` to reference, whatever `dtPrev` says."""
        if self.positionsPrev2 is None:
            return bdfCoefficients(dt, None)
        return bdfCoefficients(dt, self.dtPrev)

    def apply_position_update(self, update, spec: PositionUpdateSpec, **kwargs):
        return update_position(self, update, spec, 'position', 'position_derivative',
                               'velocity', 'velocity_derivative')

    def apply_velocity_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        return update_component(self, update, spec, 'velocity', 'velocity_derivative')

    def apply_quantity_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        return update_component(self, update, spec, 'pressure', 'pressure_derivative')

    def apply_state_update(self, update, spec: ComponentUpdateSpec, **kwargs):
        # Time is the integrator's to advance, not ours.
        position_spec = PositionUpdateSpec(derivative_dt=spec.derivative_dt,
                                           blend=spec.blend)
        self.apply_position_update(update, position_spec, **kwargs)
        self.apply_velocity_update(update, spec, **kwargs)
        self.apply_quantity_update(update, spec, **kwargs)
        return self

    def finalize(self, initialState, dt, returnValues, updateValues, weights=...,
                 *args, **kwargs):
        """Copy back the derived fields the step recomputed, apply the
        particle shift, roll the BDF history, and advance any rigid bodies.

        Thinner than `WeaklyCompressibleSystem.finalize` because there is no
        density update to reconcile -- density is invariant here.

        The particle shift (`ACSPH_PLAN.md` step 7, `PST_ALE_PLAN.md` Stage A)
        runs here rather than in the step function: Eq. (58) applies it as a
        displacement *outside* the pseudo-time loop, and `finalize` is exactly
        that point -- the step owns the dual-time solve, and the shift by
        construction happens after it has converged. Same place
        `WeaklyCompressibleSystem.finalize` runs `solveShifting`. Density is
        invariant here, but velocity and independent pressure still require
        transport after relabelling. The generic path below currently applies
        displacement/history only; the opt-in Michel trial adds full Eq58
        transport through the shared shifting gradient operators.
        """
        self.adjacency = returnValues[-1][0]
        lastState = returnValues[-1][1]
        update = updateValues[-1]
        referenceFields = getattr(update, 'referenceFields', None)
        if referenceFields is not None:
            # Reference solve is a full accepted-state map. Preserve its wall
            # closure and avoid cancellation in the derivative roundtrip.
            self.state.velocities = referenceFields['velocities']
            self.state.pressures = referenceFields['pressures']
        if getattr(update, 'positionTarget', None) is not None:
            self.state.positions = update.positionTarget
            self.positionStep = update.positionStep.detach().clone()
            self.positionLow = None if update.positionLow is None else update.positionLow.detach().clone()
        else:
            self.positionStep = None
            self.positionLow = None

        self.state.supports.copy_(lastState.supports)
        for name in ('soundspeeds', 'surfaceIndicators', 'surfaceNormals',
                     'surfaceLambdas'):
            incoming = getattr(lastState, name, None)
            current = getattr(self.state, name, None)
            if current is not None and incoming is not None:
                current.copy_(incoming)
            else:
                setattr(self.state, name,
                        incoming.clone() if incoming is not None else None)

        config = kwargs.get('config', None)
        schemeConfig = kwargs.get('schemeConfig', None)
        if referenceFields is not None:
            self.state.surfaceLambdas = referenceFields['lambdas']
            self.state.surfaceNormals = referenceFields['normals']
            self.state.surfaceIndicators = (referenceFields['edges'] > 0).to(torch.int32)

        if config is not None and schemeConfig is not None and schemeConfig.shiftProperties.active:
            # Eq. (58): the particle shift applied as a displacement outside
            # the pseudo-time loop -- see this method's own docstring. Unlike
            # `WeaklyCompressibleSystem.finalize`, the generic path does not
            # yet wire field transport here. Constant density removes density
            # transport, not the Eq58 pressure/velocity correction. The Michel
            # trial applies that correction before this coordinate update.
            with record_function("[warpSPH] - [ACSPH] - solve shifting"):
                if schemeConfig.acParams.referenceModel == 'dyngpusph-static-2d':
                    from ..modules.artificialCompressible.dyngpusphReference import external_shift
                    dx = external_shift(self.state, config, schemeConfig, dt)
                else:
                    shifted=solveShifting(
                        systemState=self.state,
                        config=config,
                        schemeConfig=schemeConfig,
                        adjacency=self.adjacency,
                        dt=dt,returnAdjacency=hasFluxBridgeWall(schemeConfig),
                    )
                    if hasFluxBridgeWall(schemeConfig):dx,shiftAdjacency=shifted
                    else:dx=shifted
                if hasFluxBridgeWall(schemeConfig):
                    from ..modules.shifting.transport import taylorShiftFields
                    from ..modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,updateFluxBridgeWall
                    # One shift iteration leaves the wall at these accepted positions;
                    # further iterations moved it, so it is updated explicitly.
                    wall=(updateFluxBridgeWall if schemeConfig.shiftProperties.iterations>1 else resolveFluxBridgeWall)(
                        self.state,config,schemeConfig,acsph_momentum=True)
                    if schemeConfig.shiftProperties.iterations>1:
                        shiftAdjacency=wall.particle_adjacency(self.state)
                    self.state.pressures,self.state.velocities=taylorShiftFields(
                        self.state,dx,config,shiftAdjacency,wall=wall)
                history_relabel = (
                    schemeConfig.acParams.referenceModel == 'dyngpusph-static-2d'
                    and getattr(getattr(schemeConfig, '_dyngpusphExecution', None),
                                'shift_history', 'source') == 'relabel')
                if self.positionLow is not None:
                    high = self.state.positions
                    total = self.positionLow + dx
                    self.state.positions = high + total
                    self.positionLow = (high - self.state.positions) + total
                    if not schemeConfig.acParams.bdfShiftCorrection and not history_relabel:
                        self.positionStep = self.positionStep + dx
                else:
                    self.state.positions = self.state.positions + dx
                # Eq. (59): D(x)/Dt must stay Lagrangian across the shift.
                # `rollHistory` below stores the *shifted* x^{n+1}, so without
                # this the next BDF difference x^{n+1} - x^n reads the shift as
                # real motion. Moving x^n (about to become x^{n-1}) by the same
                # dx cancels it -- a shift is a relabelling of where the
                # particle sits, not a displacement of the fluid.
                if history_relabel:
                    from ..modules.artificialCompressible.referenceExecution.shift_history import relabel_position_history
                    relabel_position_history(self, dx)
                elif schemeConfig.acParams.bdfShiftCorrection and self.positionsPrev is not None:
                    self.positionsPrev = self.positionsPrev + dx

        # The qualified reference path has static walls. Reconstructing their
        # world coordinates from COM-relative data introduces an extra FP32
        # perturbation (measured up to one ulp) even at zero body velocity.
        if (schemeConfig is not None
                and schemeConfig.acParams.referenceModel != 'dyngpusph-static-2d'):
            for rigidBody in schemeConfig.rigidBodies:
                rigidBody = integrateRigidBody(rigidBody, 0, 0, dt)
                self.state = updateBodyParticlesWCSPH(self.state, rigidBody)

        self.rollHistory(dt)
        return super().finalize(initialState, dt, returnValues, updateValues,
                                weights, *args, **kwargs)
