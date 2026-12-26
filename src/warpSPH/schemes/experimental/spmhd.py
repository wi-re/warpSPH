"""Stage equations for the experimental SPMHD decks."""

from dataclasses import fields, replace

import torch

from warpSPHCore.profiling import record_function
from warpSPHIntegrators.schemes import get_scheme, IntegrationSchemeType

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


def advance(system, schemeConfig, *, integrator=None, stage=spmhdStep, keepStages=False, verbose=False):
    """Advance the release clock and retain the accepted state and endpoint rates."""
    work = system.workspace
    if schemeConfig != work.clock.config:
        raise ValueError('SPMHD step configuration differs from the initialized workspace')
    if integrator is None:
        integrator = get_scheme(IntegrationSchemeType.leapFrog).function
    # The standard reuse analysis assumes an unpredicted velocity. Supply the
    # synchronized driver's prior derivative explicitly for the release map.
    result = integrator(system, system.dt, stage, schemeConfig=schemeConfig, borrowStageFields=True,
                        priorStep=system.priorStep(schemeConfig), verbose=verbose)
    if keepStages:
        # A state export includes the prior derivative, which acceptance
        # overwrites in place. The evaluated stage already has separate storage.
        prior = result.stages[0]
        update = prior.update
        retained = {field.name: value.clone() for field in fields(update)
                    if isinstance(value := getattr(update, field.name), torch.Tensor)}
        result.stages[0] = prior._replace(update=replace(update, **retained))
    system.accept(result)
    prediction = result.stages[-1].aux[1].velocities if schemeConfig.phantom else None
    work.clock.evaluate(result.state.t, prediction)
    if keepStages:
        # The stage protocol reserves a slot for adjacency. The resident
        # neighbor workspace has no standalone AdjacencyList to serialize.
        endpoint = result.stages[-1]
        result.stages[-1] = endpoint._replace(aux=endpoint.aux[1:])
    if schemeConfig.hasFixed:
        launchFixed(system.state, system.rates, system.outputDue)
    work.clock.observe(work.density.status, work.density.neighbors.status)
    return replace(result, state=system)
