"""Momentum equation source term, plain (non-renormalized) SPH divergence.

Computes `-rho * div(v)` using the standard "inconsistent" (not
gradient-renormalized) SPH divergence estimator, all-to-all with
super-symmetric support.
"""

from typing import Any
import torch
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from typing import Optional, Union, Tuple
from warpSPHCore import *

__all__ = ['computeMomentum']



from warpSPH.configurations.simulationConfig import SimulationConfig
from ...enumTypes import *


def computeMomentum(currentState: Any, config: SimulationConfig, schemeConfig: Any, adjacency: Optional[Union[AdjacencyList, CompactHashMap]], wall: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Continuity rate of the particle pairs, including boundary particles.

    ``wall`` is an optional element-wall contribution in density-rate units,
    added to the particle rate (see `elementWall.continuityWallRate`).
    """
    with record_function("[warpSPH] - computeMomentum"):
        drhodt = -currentState.densities * warpOperation(
            currentState,
            OperationProperties(
                kernel = config.kernel,
                operation = WarpOperation.Divergence,
                supportMode = SupportScheme.SuperSymmetric,
                operationMode = OperationDirection.AllToAll,
                gradientMode = GradientScheme.Difference
            ),
            queryValues = currentState.velocities,
            domain = config.domain,
            adjacency = adjacency,
            consistentDivergence = False
        )
        if wall is not None:
            drhodt = drhodt + wall
        return drhodt
