"""Stage equations for the experimental SPMHD decks."""

from warpSPHCore.profiling import record_function

from ...modules.adaptiveSupport import solveStageSupport
from ...modules.spmhd.boundaries import launchFixed
from ...modules.spmhd.rates import launchPhantomViscosityTarget, launchRates


def prepareSPMHD(system, schemeConfig, rates, config=None):
    solveStageSupport(system, system.state, config, schemeConfig, computeDensity=True,
                      resident=system.workspace.density, densityRates=rates)


def evaluateSPMHD(system, schemeConfig, rates, config=None):
    """Evaluate one prepared state, including its adaptive support and density."""
    state = system.state
    density = system.workspace.density
    with record_function('[warpSPH] - [SPMHD] stage preparation'):
        prepareSPMHD(system, schemeConfig, rates, config)
        if schemeConfig.hasFixed:
            launchFixed(state)
    with record_function('[warpSPH] - [SPMHD] particle rates'):
        if schemeConfig.phantom:
            # The switch uses the retained acceleration, before it is overwritten.
            launchPhantomViscosityTarget(state, schemeConfig, density.neighbors, system.rates.dvdt,
                                         rates.drhodt, rates.viscosityTarget, evaluatedH=density.phantomEvaluatedH)
        launchRates(state, schemeConfig, density.neighbors, rates,
                    ghostViscosity=system.ghostViscosity)
    return rates, system.adjacency, state


def spmhdStep(system, dt, config=None, *, schemeConfig, verbose=False, borrowStageFields=False):
    """Return the update and stage auxiliary data for warpSPHIntegrators."""
    return evaluateSPMHD(system, schemeConfig, system.workspace.stageRates, config)
