"""Adaptive timestep for the (fully) compressible system.

Computes the CFL-limited timestep from the minimum sound-crossing time over
the current sound speeds (via the ideal-gas EOS) and smoothing lengths.
Shared CRKSPH also bounds the time for particles to approach across one
nominal spacing using a Galilean-invariant upper bound on pair speed.
The result is
clamped to `[config.minDt, config.maxDt]` and to at most
`config.dtGrowthFactor` times the previous `dt`. Falls back to the
caller-supplied fixed `dt` (raising if none given) when `config.adaptiveDt`
is disabled. Returns a `torch.Tensor`, not a Python float, when adaptive --
`c_s` depends on state, so keeping it a tensor preserves the gradient back to
state for anyone differentiating through a rollout; float-converting is left
to the caller (see runner.py's `_scalar`).
"""

from warpSPH.utils.support import volumeToSupport

from ...systems.compressibleMonaghan import CompressibleState, CompressibleSystem
from ...configurations.compressibleConfig import CompressibleSPHConfig
from ...configurations.simulationConfig import SimulationConfig
from typing import Optional, Union
from warpSPHCore import *
from ...modules.eos import evaluateEOS
import torch

__all__ = ['computeTimestep']

def computeTimestep(
    system: CompressibleSystem,
    config: SimulationConfig,
    compParams: CompressibleSPHConfig,
    dt: Optional[Union[float, torch.Tensor]] = None,
):
    if config.adaptiveDt:
        # 
        targetCFL = config.cflFactor
        # The initial state contains density and pressure
        # we can get the internal energies for each state via the gas EOS
        u = system.state.internalEnergies
        rho = system.state.densities
        commonCRK = getattr(compParams, 'commonDefaults', False)
        cold = None
        if commonCRK and any(x.requires_grad or torch.autograd.forward_ad.unpack_dual(x).tangent is not None
                             for x in (u, rho)):
            # The sound-speed derivative is singular at zero energy. Restore
            # the zero sound speed after evaluating a safe EOS input.
            cold = u == 0
            u = u.masked_fill(cold, 1.)
        _, _, _, c_s = evaluateEOS(rho, system.state.materials, compParams, u=u)
        if cold is not None:
            c_s = c_s.masked_fill(cold & torch.isfinite(c_s), 0.)


        # print(f"Initial internal energy: u (min: {u.min()}, max: {u.max()}, mean: {u.mean()})")
        # print(f"Initial sound speed: c_s (min: {c_s.min()}, max: {c_s.max()}, mean: {c_s.mean()})")

        # u_left = leftState.p / ((gamma - 1) * leftState.rho)
        # u_right = rightState.p / ((gamma - 1) * rightState.rho)
        # # this then gives us the speed of sound for each state, which we can use to determine the initial timestep based on the CFL condition
        # c_s_left =  np.sqrt(u_left * gamma * (gamma - 1))
        # c_s_right =  np.sqrt(u_right * gamma * (gamma - 1))

        # We cab then get the minimum support radius based on the initial sampling and use this to get the initial timestep
        # The sampling is done such that with a sampling ratio of 1 th left and right states each have nx particles
        # The sampling ratio then reduces the number of particles by that factor
        # accordingly, the higher resolution is always the unmultiplied L/2 /nx
        # L = config.domain.max - config.domain.min
        # dx = L / (nx * 2)
        h = volumeToSupport(config.dx, config.targetNeighbors, config.dim)
        h = system.state.supports.min()
        xi = float(sphKernel_xi(config.kernel.value, config.dim))
        # xi = 1

        if commonCRK:
            # The velocity box diagonal bounds every pair's velocity difference
            # without a neighbor traversal. R/n_h is the nominal particle spacing
            # for compact support R. Retain the existing acoustic limit.
            velocity = system.state.velocities
            relativeSpeed = torch.linalg.vector_norm(velocity.amax(dim=0) - velocity.amin(dim=0))
            signal = torch.maximum(c_s.max() * xi, relativeSpeed * config.n_h)
            noSignal = signal == 0
            acousticOrMotion = targetCFL * h / signal.masked_fill(noSignal, 1.)
            bounded = acousticOrMotion.masked_fill(noSignal, config.maxDt).clamp(
                min=config.minDt, max=config.maxDt)
            return bounded if dt is None else bounded.clamp_max(config.dtGrowthFactor * dt)

        dt_cfl_left = targetCFL * h / (c_s * xi)
        initial_dt = torch.min(dt_cfl_left)
        if initial_dt < config.minDt:
            print(f"Warning: initial dt {initial_dt.item()} is less than minDt {config.minDt}. Clamping to minDt.")
        initial_dt = torch.clamp(initial_dt, min=config.minDt, max=config.maxDt)
        if dt is not None and initial_dt > config.dt:
            initial_dt = torch.clamp(initial_dt, max=config.dtGrowthFactor * config.dt)
        # Kept as a tensor (not .item()'d) so a genuinely adaptive dt -- itself a
        # function of state via c_s above -- carries a gradient back to state for
        # anyone differentiating through a rollout. Plain-float call sites must
        # convert explicitly at their own reporting/bookkeeping boundary (see
        # runner.py's `_scalar`), not have that decision made for them here.
        return initial_dt
    else:
        requested = dt if dt is not None else config.dt
        if requested is not None:
            return requested
        else:
            raise ValueError("dt must be provided if adaptiveDt is False")
