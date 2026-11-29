"""XSPH velocity smoothing, a velocity-filter dissipation of the omniSPH / `DFSPH2D` incompressible loop (post-solve, applied to the velocity, not forces).

    XSPH      v_i += sum_j c_j V_j W_ij (v_j - v_i)                     isotropic smoothing toward the neighbourhood mean; pairwise antisymmetric for a uniform c, so it conserves momentum

`computeXSPH` takes the fluid coefficient and, for boundary-particle scenes, a wall coefficient (the neighbouring wall particles enter with their own `v_j`, 0 for static ones, so their term is a drag
-- omniSPH's `BXSPH` without the wall-normal projection).
The weights are the apparent volumes `m_j / rho_j` of `WarpOperation.Interpolate` (`DFSPH2D` writes `2 V_j / (rho_i + rho_j)`; the two agree to the density variation, ~1 %).
"""
from typing import Any, Optional

import torch

from warpSPHCore import *

from ...enumTypes import *

__all__ = ['computeXSPH']

F64 = torch.float64


def computeXSPH(state: Any, config: Any, schemeConfig: Any, adjacency: Any,
                fluidCoefficient: Optional[float] = None, boundaryCoefficient: Optional[float] = None) -> torch.Tensor:
    """The XSPH velocity increment `sum_j c_j V_j W_ij (v_j - v_i)` of the fluid rows (zero on every other row); `WarpOperation.Interpolate` computes `sum_j V_j g_j W_ij`, so folding the per-kind
    coefficient into the reference values collapses the fluid smoothing and the wall-particle drag into `interp(c v) - v_i interp(c)`.

    `fluidCoefficient` / `boundaryCoefficient` default to `schemeConfig.xsphCoefficient` / `schemeConfig.xsphBoundaryCoefficient` (0: off). Both zero returns zeros without a launch."""
    cf = float(getattr(schemeConfig, 'xsphCoefficient', 0.0) if fluidCoefficient is None else fluidCoefficient)
    cb = float(getattr(schemeConfig, 'xsphBoundaryCoefficient', 0.0) if boundaryCoefficient is None else boundaryCoefficient)
    if cf == 0.0 and cb == 0.0:
        return torch.zeros_like(state.velocities)
    fluid = state.kinds == 0
    c = torch.where(fluid, torch.full_like(state.densities, cf), torch.full_like(state.densities, cb))
    props = OperationProperties(kernel=config.kernel, operation=WarpOperation.Interpolate, supportMode=SupportScheme.SuperSymmetric)
    cv = warpOperation(state, props, domain=config.domain, referenceValues=state.velocities * c.unsqueeze(-1), adjacency=adjacency)
    cc = warpOperation(state, props, domain=config.domain, referenceValues=c, adjacency=adjacency)
    dv = cv - state.velocities * cc.unsqueeze(-1)
    return torch.where(fluid.unsqueeze(-1), dv, torch.zeros_like(dv))
