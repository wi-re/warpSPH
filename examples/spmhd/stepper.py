"""Advance the unregistered benchmark through the shared synchronized leapfrog."""
from warpSPHCore.profiling import record_function
from warpSPHIntegrators.schemes import get_scheme, IntegrationSchemeType

from warpSPH.modules.spmhd.boundaries import launchFixed
from warpSPH.schemes.experimental.spmhd import spmhdStep
from warpSPH.utils.cudaGraph import captureResidentStep


def advance(system, config):
    """Take one step from the release's retained endpoint rates."""
    work = system.workspace
    if config != work.clock.config:
        raise ValueError('SPMHD step configuration differs from the initialized workspace')
    # Use the registered synchronized driver with the release's predicted
    # endpoint. The generic reuse analysis assumes an unpredicted velocity.
    integrator = get_scheme(IntegrationSchemeType.leapFrog)
    result = integrator(system, system.dt, spmhdStep, schemeConfig=config, borrowStageFields=True,
                        priorStep=system.priorStep(config))
    system.accept(result)
    work.clock.evaluate(result.state.t, result.stages[-1].aux[1].velocities if config.phantom else None)
    if config.hasFixed:
        launchFixed(system.state, system.rates, system.outputDue)
    work.clock.observe(work.density.status, work.density.neighbors.status)


class SPMHDGraph:
    """Hold the trajectory buffers for the lifetime of the validation graph."""

    def __init__(self, system, config):
        if config != system.workspace.clock.config:
            raise ValueError('SPMHD graph configuration differs from the initialized workspace')
        self.system = system
        self.launches = 0
        self.graph = captureResidentStep(lambda: advance(system, config), system.running)

    def step(self):
        with record_function('[warpSPH] - [SPMHD] CUDA replay'):
            self.graph.replay()
        self.launches += 1
