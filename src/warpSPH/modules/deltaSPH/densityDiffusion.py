"""Public entry point for the delta-SPH density-diffusion term `drhodt_diss`:
scales `computeDensityDiffusionDeltaSPH`'s raw (unscaled) divergence output
by `delta * (H / 2) * c_s`, where `H` is the compact support radius,
`delta` is `schemeConfig.diffusionParams.densityDelta` and `c_s` is the
configured sound speed. Which density-diffusion
formulation is evaluated (delta-SPH, non-renormalized, density-only, ...) is
selected via `schemeConfig.diffusionParams.densityDiffusionTerm`
(`DensityDiffusionScheme`) and forwarded to the underlying kernel; the caller
(`schemes/weaklyCompressible/deltaSPH.py`) is responsible for only supplying `gradRho`/`gradRhoL`
when the selected scheme actually needs them.

`computeScalarFieldDiffusion` is the same operator with neither the field nor
the prefactor fixed: it returns the raw (unscaled) divergence for any scalar
field, which is what ACSPH needs (ACSPH_PLAN.md Sec. 4.3 -- its pressure
smoothing operators carry a `k2 = 0.1 h beta` prefactor, not delta-SPH's
`delta h c_s`, and `beta` is a pseudo-time wave speed with no `c_s` behind it).
`computeDensityDiffusion` is the delta-SPH specialisation of it.
"""

from typing import Any
import torch
from ...utils.syncFree import deviceConstant
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from typing import Optional, Union, Tuple
from warpSPHCore import *




from warpSPH.configurations.simulationConfig import SimulationConfig
from ...enumTypes import *

from .wp_densityDelta import computeDensityDiffusionDeltaSPH

__all__ = ['computeDensityDiffusion', 'computeScalarFieldDiffusion']

def computeScalarFieldDiffusion(currentState: Any, config: SimulationConfig, adjacency: Optional[Union[AdjacencyList, CompactHashMap]], scheme: DensityDiffusionScheme, gradField: Optional[torch.Tensor] = None, gradFieldL: Optional[torch.Tensor] = None, field: Optional[torch.Tensor] = None, operationMode: OperationDirection = OperationDirection.AllToAll, rho0: Optional[float] = None, c0: Optional[float] = None, gravity: Optional[torch.Tensor] = None, *, originalDBC: bool = False, gamma: Optional[float] = None, sweepWrites: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The raw (unscaled) delta-SPH diffusion divergence for an arbitrary scalar
    `field` and its gradients. `field=None` diffuses the state's density, i.e.
    reproduces `computeDensityDiffusion` without its prefactor. No
    `schemeConfig`: nothing here is scheme-specific, which is the point -- see
    the module docstring.

    `operationMode` defaults to `AllToAll` (unchanged for every caller besides
    `computeDensityDiffusion`, e.g. ACSPH's pressure smoothing).

    `rho0`/`c0`/`gravity` are only read by `DensityDiffusionScheme.
    moltenicolagrossi2009`/`.fourtakas2019` -- every other scheme ignores
    them, so callers that never select those two need not supply them."""
    with record_function("[warpSPH] - (deltaSPH) - computeScalarFieldDiffusion"):
        return computeDensityDiffusionDeltaSPH(
            currentState,
            operationProperties = OperationProperties(
                kernel = config.kernel,
                operation = WarpOperation.Divergence,
                supportMode = SupportScheme.SuperSymmetric,
                operationMode = operationMode,
            ),
            domain = config.domain,
            adjacency = adjacency,
            queryGradRho = gradField,
            queryGradRhoL = gradFieldL,
            queryField = field,
            densityScheme = scheme,
            rho0 = rho0, c0 = c0, gravity = gravity, originalDBC = originalDBC, gamma = gamma,
            sweepWrites = sweepWrites,
        )


def computeDensityDiffusion(currentState: Any, config: SimulationConfig, schemeConfig: Any, adjacency: Optional[Union[AdjacencyList, CompactHashMap]], gradRho: Optional[torch.Tensor], gradRhoL: Optional[torch.Tensor], *, sweepWrites: Optional[torch.Tensor] = None) -> torch.Tensor:
    with record_function("[warpSPH] - (deltaSPH) - computeDensityDiffusion"):
        mode = schemeConfig.diffusionParams.densityDiffusionTerm
        if mode == DensityDiffusionScheme.dualsphysicsNone:
            return torch.zeros_like(currentState.densities)
        delta = schemeConfig.diffusionParams.densityDelta
        from ...configurations.weaklyCompressible import Sun2017DeltaSPHConfig

        sun2017 = isinstance(schemeConfig, Sun2017DeltaSPHConfig)
        drhodt_scaling = delta * currentState.supports / 2.0 * schemeConfig.fluid.fixedSoundSpeed
        # Both reference schemes include physical sampled walls in the sum.
        # The generic delta-SPH operator diffuses between fluid particles.
        stock = mode in DualDensityModes
        hydrostatic = mode in (DensityDiffusionScheme.dualsphysicsDDT2, DensityDiffusionScheme.dualsphysicsDDT2Full)
        gravityVec = None
        if ((hydrostatic or mode == DensityDiffusionScheme.fourtakas2019)
                and schemeConfig.gravityConfig.active):
            direction = schemeConfig.gravityConfig.direction
            if not isinstance(direction, torch.Tensor):
                direction = deviceConstant(direction, currentState.positions.dtype, currentState.positions.device)
            gravityVec = direction[:currentState.positions.shape[1]] * schemeConfig.gravityConfig.magnitude

        drhodt_diss = drhodt_scaling * computeScalarFieldDiffusion(
            currentState, config, adjacency,
            mode,
            gradField = gradRho, gradFieldL = gradRhoL,
            operationMode = OperationDirection.AllToFluid if sun2017 or stock else OperationDirection.FluidToFluid,
            rho0 = schemeConfig.fluid.restDensity,
            c0 = None if mode == DensityDiffusionScheme.dualsphysicsDDT1 else schemeConfig.fluid.fixedSoundSpeed,
            gamma = schemeConfig.fluid.polytropicExponent if hydrostatic else None,
            originalDBC = stock and schemeConfig.mdbcDensityScheme == "dualsphysicsDBC",
            gravity = gravityVec, sweepWrites = sweepWrites,
        )
        return drhodt_diss