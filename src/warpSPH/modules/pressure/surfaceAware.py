"""Case/scheme-facing wrapper around `wp_surfaceAware.computePressureSurfaceAwareWarp`:
assembles the operation properties (`SupportScheme.SuperSymmetric`) and
forwards the current pressures, the configured pressure-force formulation
(`schemeConfig.pressureForceTerm`) and the surface-indicator mask consumed
by the Antuono surface-aware term. Given the evaluation's `StageLoads`, it
also measures the pressure force the fluid exerts on each sampled wall row
(`pressureReactionOnWalls`).
"""

from typing import Any
import torch
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from typing import Optional, Union, Tuple
from warpSPHCore import *




from warpSPH.configurations.simulationConfig import SimulationConfig
from ...enumTypes import *
from .wp_surfaceAware import computePressureSurfaceAwareWarp

__all__ = ['computePressureForceSurfaceAware', 'antuonoSwitch', 'pressureReactionAvailable', 'pressureReactionOnWalls']


def antuonoSwitch(pressures: torch.Tensor, surfaceIndicators: torch.Tensor) -> torch.Tensor:
    """The Antuono switch s of the pressure force (`p_i + s p_j` form): +1 where the pressure is non-negative or the particle is a free-surface particle, -1 elsewhere."""
    return torch.where((pressures >= 0) | (surfaceIndicators == 1), torch.ones_like(pressures), -torch.ones_like(pressures))

def _usesDualPressure(schemeConfig):
    from ...configurations.weaklyCompressible import DualSPHysicsConfig
    return (isinstance(schemeConfig, DualSPHysicsConfig)
            and schemeConfig.pressureForceTerm == PressureForceScheme.nonConservative)


def pressureReactionAvailable(schemeConfig: Any) -> bool:
    """Whether the wall reaction of the configured pressure force has an evaluation here.

    The reaction is evaluated from the wall row with the pair pressure the
    fluid particle uses (`pressureReactionOnWalls`). The `symmetric` form
    weights it by the wall row's density and a renormalized force applies the
    fluid particle's own matrix to the kernel gradient; neither is a wall-row
    pair pressure, so their pressure load stays unmeasured. The fluid solve is
    unaffected.
    """
    return (schemeConfig.pressureForceTerm != PressureForceScheme.symmetric
            and not getattr(schemeConfig, 'pressureForceRenormalized', False))


def pressureReactionOnWalls(currentState: Any, config: SimulationConfig, schemeConfig: Any,
                            adjacency: Optional[Union[AdjacencyList, CompactHashMap]], stageLoads: Any) -> None:
    """Add the fluid's pressure force on each sampled wall row to its load.

    Fluid particle f takes `a_f = -(1/rho_f) sum_b V_b p_fb grad_f W_fb` from
    wall row b, with the pair pressure `p_fb` of its own form. The force on b
    is the opposite of `m_f a_f`, `F_b = -V_b sum_f V_f p_fb grad_b W_bf`. With
    `p_fb = q_b + r_f` that is `m_b` times the `nonConservative` operator
    evaluated at b over its fluid neighbours with query pressures `q` and
    reference pressures `r`: `conservative` gives `(p, -p)`, `nonConservative`
    `(p, p)`, Antuono `(p, s p)` with the fluid's switch `s`, `i` `(0, p)` and
    `j` `(p, 0)`. Without an evaluation (`pressureReactionAvailable`) the
    pressure channel stays unmeasured.
    """
    if not pressureReactionAvailable(schemeConfig):
        return
    pressures = currentState.pressures
    term = schemeConfig.pressureForceTerm
    zero = torch.zeros_like(pressures)
    if term == PressureForceScheme.conservative:
        query, reference = pressures, -pressures
    elif term == PressureForceScheme.nonConservative:
        query, reference = pressures, pressures
    elif term == PressureForceScheme.Antuono:
        query, reference = pressures, antuonoSwitch(pressures, currentState.surfaceIndicators) * pressures
    elif term == PressureForceScheme.i:
        query, reference = zero, pressures
    elif term == PressureForceScheme.j:
        query, reference = pressures, zero
    else:
        raise NotImplementedError(f'No wall reaction for the {term.name} pressure force')
    acceleration = computePressureSurfaceAwareWarp(
        currentState,
        operationProperties=OperationProperties(
            kernel=config.kernel,
            supportMode=SupportScheme.SuperSymmetric,
            operationMode=OperationDirection.FluidToBoundary,
        ),
        domain=config.domain,
        adjacency=adjacency,
        queryPressures=query,
        referencePressures=reference,
        pressureTerm=PressureForceScheme.nonConservative,
        dualsphysics=_usesDualPressure(schemeConfig),
    )
    from ...rigidBody.loads import BodyLoadChannel, wallForces
    rows = currentState.sampledWallRows.rows
    forces = wallForces(stageLoads, currentState, BodyLoadChannel.pressure)
    forces += currentState.masses.index_select(0, rows)[:, None] * acceleration.index_select(0, rows)


def computePressureForceSurfaceAware(currentState: Any, config: SimulationConfig, schemeConfig: Any, adjacency: Optional[Union[AdjacencyList, CompactHashMap]], renormalizationState: Optional[Any] = None,
                                     stageLoads: Optional[Any] = None, *, operationMode=OperationDirection.AllToAll) -> torch.Tensor:
    """Surface-aware pressure force of the particle pairs, including boundary particles.

    With `stageLoads` that have sampled wall rows, the fluid's pressure force
    on each of them is added to its pressure channel.
    """
    with record_function("[warpSPH] - computePressureForceSurfaceAware"):
        if stageLoads is not None and currentState.sampledWallRows.rows.shape[0] > 0:
            pressureReactionOnWalls(currentState, config, schemeConfig, adjacency, stageLoads)
        dvdt = computePressureSurfaceAwareWarp(
            currentState,
            operationProperties = OperationProperties(
                kernel = config.kernel,
                supportMode = SupportScheme.SuperSymmetric,
                operationMode = operationMode,
            ),
            domain = config.domain,
            adjacency = adjacency,
            queryPressures = currentState.pressures,
            pressureTerm = schemeConfig.pressureForceTerm,
            dualsphysics = _usesDualPressure(schemeConfig),
            querySurfaceMask = currentState.surfaceIndicators,
            # `renormalizationState` (`None` unless the caller opts in via
            # `schemeConfig.pressureForceRenormalized`) makes
            # `wp_surfaceAware.py`'s existing but previously-unused
            # `useGradientRenormalization`/`Li` path apply the same L matrix
            # `deltaSPH.py` already computes for `gradRhoL` to this kernel
            # gradient too. See `configurations/weaklyCompressible.py`'s
            # `pressureForceRenormalized` docstring.
            renormalizationState = renormalizationState,
        )
        return dvdt
