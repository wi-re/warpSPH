"""Public dispatcher for the gravity subpackage: returns zeros when
`schemeConfig.gravityConfig.active` is False, otherwise routes to
`directional.computeDirectionalGravity`, `pointGravity.computePointGravity`,
or `potentialField.computePotentialFieldGravity` based on
`schemeConfig.gravityConfig.type` (raises `ValueError` for any other
`GravityType`).
"""

from typing import Any
import torch
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
from typing import Optional, Union, Tuple
from warpSPHCore import *




from warpSPH.configurations.simulationConfig import SimulationConfig
from ...enumTypes import *
from ...configurations.moduleConfigurations.gravity import GravityType, gravityConfiguration

from .directional import computeDirectionalGravity
from .bodyWeight import addBodyWeights
from .pointGravity import computePointGravity
from .potentialField import computePotentialFieldGravity

__all__ = ['computeGravity']

def computeGravity(currentState: Any, config: SimulationConfig, schemeConfig: Any, adjacency: Optional[Union[AdjacencyList, CompactHashMap]],
                   bodyLoads: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Gravitational acceleration of every particle row.

    With `bodyLoads`, the `(B, C, 3)` stage load of the state's rigid bodies,
    each dynamic body's weight is also added to its gravity channel
    (`bodyWeight.addBodyWeights`).
    """
    with record_function("[warpSPH] - computeGravity"):
        if bodyLoads is not None:
            addBodyWeights(currentState, schemeConfig.gravityConfig, bodyLoads)
        if schemeConfig.gravityConfig.active is False:
            return torch.zeros_like(currentState.velocities)
        gravityType = schemeConfig.gravityConfig.type
        if gravityType == GravityType.Directional:
            return computeDirectionalGravity(currentState, config, schemeConfig, adjacency)
        elif gravityType == GravityType.PointSource:
            return computePointGravity(currentState, config, schemeConfig, adjacency)
        elif gravityType == GravityType.PotentialField:
            return computePotentialFieldGravity(currentState, config, schemeConfig, adjacency)
        else:
            raise ValueError(f"Unsupported gravity type: {gravityType}")