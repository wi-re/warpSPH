"""Original DualSPHysics mDBC density fit (JSphCpu_mdbc::InteractionMdbcCorrectionT2)."""
import torch
from warpSPHCore import OperationDirection

from ..liu.interp import interpolateLiuLiu
from ...utils.syncFree import cachedKindIndex
from ._ghostAdjacency import ghostAdjacency


# Both stock modes advance wall density by boundary-to-fluid continuity.
INTEGRATED_WALL_DENSITY = ('dualsphysicsOriginal', 'dualsphysicsDBC')


def reconstructOriginalMdbc(state, config, adjacency, rho0):
    """Project the ghost fit to nonzero-normal wall sites; retain DBC rows."""
    ghosts = cachedKindIndex(state.kinds, 2, config)
    if ghosts.numel() == 0:
        return state.densities
    walls = state.ghostIndices.index_select(0, ghosts)
    offset = state.ghostOffsets.index_select(0, ghosts)
    value, gradient, _, matrix, rhs, fit = interpolateLiuLiu(
        queryPositions=state.positions.index_select(0, ghosts),
        referenceParticles=state, referenceQuantities=state.densities - rho0,
        config=config, adjacency=ghostAdjacency(adjacency, ghosts),
        direction=OperationDirection.FluidToGhost, neighbor_threshold=0,
        determinantThreshold=1e-3, syncFree=True)

    # The fit uses x_fluid - x_ghost; the wall is at x_ghost - offset.
    projected = value - (offset * gradient).sum(dim=-1)
    weight = matrix[:, 0, 0]
    shepard = rhs[:, 0] / torch.where(weight > 0, weight, 1.0)
    delta = torch.where(fit, projected, torch.where(weight > 0, shepard, 0.0))
    wallDensity = torch.where(offset.ne(0).any(dim=-1), rho0 + delta,
                              state.densities.index_select(0, walls))
    return state.densities.index_copy(0, walls, wallDensity)
