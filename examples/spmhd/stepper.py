"""Compatibility imports for the SPMHD reference and profiling tools."""
from functools import partial

from warpSPH.schemes.experimental.spmhd import advance
from warpSPH.utils.cudaGraph import GraphedResidentStep


class SPMHDGraph(GraphedResidentStep):
    def __init__(self, system, config):
        if config != system.workspace.clock.config:
            raise ValueError('SPMHD graph configuration differs from the initialized workspace')
        super().__init__(partial(advance, schemeConfig=config), system)

    @property
    def system(self):
        return self.result.state

    @property
    def launches(self):
        return self.replays

    def step(self):
        self()
