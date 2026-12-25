"""The adaptive support solve of one scheme stage, with list, grid or resident storage.

`solveStageSupport` is what a compressible step does first: solve for the supports `h` (the Owen / Monaghan / number-density scheme of
`schemeConfig.adaptiveSupportScheme`), and leave `state.supports` and `state.densities` set. Which neighbour structure the solve looks at
depends on how the step runs:

* resident mode: a persistent grid and fixed-capacity adjacency are refreshed
  by the device solve. Density and its derivative are evaluated together.
* list mode (default): the solve walks the Verlet list of the system, validates it ONCE against the particles and every support it
  used (`validateOnce`, a device-side convergence test; `rebuildSlack` rebuilds early at stage 0 of a multi-stage tableau), and leaves
  the list on `system.adjacency`, valid for the new supports: the step needs no check of its own afterwards.
* grid mode (`onGrid`, CompSPH's graph step): the solve runs on the system's fixed-shape support grid (a graph-replayed build, no host
  read) and looks at no list at all; the pair list is then built or checked by `utils.pairList.stagePairList`.

By default the densities the solve returns are the particles' current ones (`computeDensity=False`): most callers sum their own density next.
"""

from warpSPH.configurations.compute import neighborSearchOptions

from warpSPHCore import SupportScheme

from .optimalSupport import evaluateOptimalSupport

__all__ = ['solveStageSupport']


def solveStageSupport(system, state, config, schemeConfig, *, onGrid: bool = False, rebuildSlack: float = 0.0,
                      computeDensity: bool = False, listBuilder=None, numberDensitySums=None,
                      resident=None, densityRates=None) -> None:
    """Solve for the stage's supports; sets `state.supports` / `state.densities` (and, in list mode, `system.adjacency`).
    `computeDensity=True` also returns the closing summation density (for a step that builds on it, e.g. Inutsuka's Gaussian h).
    `numberDensitySums` optionally supplies the constraint's own (n, dn/dh)
    on a list, so its solve and subsequent thermodynamic closure use the same
    discrete kernel. Other support schemes keep their existing operators.
    """
    if resident is not None:
        if onGrid or listBuilder is not None or numberDensitySums is not None or rebuildSlack:
            raise ValueError('Resident support owns its grid and adjacency')
        if not computeDensity or densityRates is None:
            raise ValueError('Resident support requires summation density and its rate buffers')
        system.adjacency = resident.refresh(state, densityRates)
        return
    if onGrid:
        from ..compSPH.supportGrid import ensureSupportGrid, noteOutgrown, refreshSupportGrid       # (the grid belongs to the CompSPH step; not needed in list mode)
        holder = ensureSupportGrid(system.supportGrid, state, config)
        info = {}
        rho, h, *_ = evaluateOptimalSupport(
            state, config, schemeConfig, SupportScheme.Gather, None, computeDensity=computeDensity,
            grid=refreshSupportGrid(holder, state), gridRadius=holder.radius, info=info)
        noteOutgrown(holder, info)
        state.supports, state.densities = h, rho
        return
    if listBuilder is not None:
        # Select/validate the pinned candidate after startStage's latest-list
        # handoff, before any speculative support iteration uses it.
        system.adjacency = listBuilder(state, domain=config.domain, verletScale=config.verletScale,
            supportMode=SupportScheme.SuperSymmetric, priorNeighborhood=system.adjacency,
            verbose=False, **neighborSearchOptions(config))
    rho, h, system.adjacency, *_ = evaluateOptimalSupport(
        state, config, schemeConfig, SupportScheme.Gather, system.adjacency,
        validateOnce=True, rebuildSlack=rebuildSlack, computeDensity=computeDensity, listBuilder=listBuilder,
        numberDensitySums=numberDensitySums)
    state.supports, state.densities = h, rho
