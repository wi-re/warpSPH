"""Momentum equation source term, plain (non-renormalized) SPH divergence.

Computes `-rho * div(v)` using the standard "inconsistent" (not
gradient-renormalized) SPH divergence estimator, all-to-all with
super-symmetric support.
"""

from typing import Any
import torch
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from typing import TYPE_CHECKING, Optional, Union, Tuple
from warpSPHCore import *

if TYPE_CHECKING:
    from warpSPHBoundaries.fluxbridge import BoundaryAdjacency

__all__ = ['computeMomentum']



from warpSPH.configurations.simulationConfig import SimulationConfig
from ...enumTypes import *


def computeMomentum(currentState: Any, config: SimulationConfig, schemeConfig: Any, adjacency: Optional[Union[AdjacencyList, CompactHashMap]],
                    boundaryAdjacency: Optional['BoundaryAdjacency'] = None, *,
                    operationMode=OperationDirection.AllToAll) -> torch.Tensor:
    """Continuity rate of the particle pairs, including boundary particles.

    With `boundaryAdjacency`, the rate also contains the analytic wall term
    of the state's non-particle bodies (`elementWall.continuityWallRate`).
    Schemes leave it off until every wall role of a step is available.
    """
    with record_function("[warpSPH] - computeMomentum"):
        drhodt = -currentState.densities * warpOperation(
            currentState,
            OperationProperties(
                kernel = config.kernel,
                operation = WarpOperation.Divergence,
                supportMode = SupportScheme.SuperSymmetric,
                operationMode = operationMode,
                gradientMode = GradientScheme.Difference
            ),
            queryValues = currentState.velocities,
            domain = config.domain,
            adjacency = adjacency,
            consistentDivergence = False
        )
        if boundaryAdjacency is not None:
            from .elementWall import continuityWallRate
            drhodt = drhodt + continuityWallRate(boundaryAdjacency, currentState, config.domain, config.kernel,
                                               mirrored=schemeConfig.elementMirrorPressure)
        return drhodt
