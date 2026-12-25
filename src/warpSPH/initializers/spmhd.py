"""Allocate the experimental SPMHD system and prepare the initial derivative."""

from dataclasses import dataclass

import torch
import warp as wp
from warpSPHCore import DomainDescription
from warpSPHCore.type_config import get_torch_precision

from ..modules.spmhd.boundaries import launchFixed
from ..modules.spmhd.density import SPMHDDensity
from ..schemes.experimental.spmhd import evaluateSPMHD, prepareSPMHD
from ..modules.timestep.spmhd import DECISION_FIELDS, SPMHDTimestep
from ..systems.spmhd import SPMHDSystem, SPMHDUpdate
from ..utils.cudaGraph import forkedStream


@dataclass
class SPMHDWorkspace:
    stageRates: SPMHDUpdate
    density: SPMHDDensity
    clock: SPMHDTimestep


def _validate(state, config):
    n = len(state.positions)
    if n == 0:
        raise ValueError('SPMHD requires a nonempty particle state')
    if not state.positions.is_cuda:
        raise ValueError('The experimental SPMHD solver requires CUDA particle storage')
    device, dtype = state.positions.device, get_torch_precision()
    for name, width in (('positions', config.dim), ('velocities', 3), ('field', 3)):
        value = getattr(state, name)
        if value.shape != (n, width) or value.device != device or value.dtype != dtype or not value.is_contiguous():
            raise ValueError(f'{name} must be contiguous {dtype} on {device}, shape {(n, width)}')
    for name in ('supports', 'masses', 'densities', 'internalEnergies', 'viscosity', 'resistivity',
                 'cleaning', 'smoothingLengths', 'omega', 'kinds', 'fixedParent'):
        value = getattr(state, name)
        expectedType = torch.int32 if name in ('kinds', 'fixedParent') else dtype
        if value.shape != (n,) or value.device != device or value.dtype != expectedType or not value.is_contiguous():
            raise ValueError(f'{name} must be contiguous {expectedType} on {device}, shape {(n,)}')


def initializeSPMHD(state, config, *, maxSupport, neighborsPerParticle=128):
    """Convert primitive input B and evaluate the initial release rates."""
    if state.fixedParent is None:
        state.fixedParent = torch.full_like(state.kinds, -1)
    _validate(state, config)
    x = state.positions
    domain = DomainDescription(x.new_tensor(config.xmin), x.new_tensor(config.xmax),
                               x.new_full((config.dim,), config.dim == 2, dtype=torch.bool), config.dim)
    def intFlag(value=0):
        return x.new_full((1,), value, dtype=torch.int32)

    system = SPMHDSystem(state=state, domain=domain, rates=SPMHDUpdate.allocate(state),
                         t=x.new_zeros(1), dt=x.new_zeros(1), lastDt=x.new_zeros(1),
                         step=intFlag(), outputIndex=intFlag(), outputDue=intFlag(1), finished=intFlag(),
                         running=intFlag(1), decision=x.new_empty(len(DECISION_FIELDS)))
    wp.init()
    with forkedStream({}, 'SPMHD startup', device=x.device):
        stream = wp.get_stream(str(x.device))
        for module in ('boundaries', 'rates'):
            wp.load_module(f'warpSPH.modules.spmhd.{module}', device=stream.device)
        density = SPMHDDensity(state, config, maxSupport=maxSupport, neighborsPerParticle=neighborsPerParticle)
        clock = SPMHDTimestep(system, config)
        system.workspace = SPMHDWorkspace(SPMHDUpdate.allocate(state), density, clock)
        system.adjacency = density.neighbors.adjacency

        # The release first enters primitive2conservative, then evaluates
        # derivs before writing step zero. The first clock advance uses dt=0.
        prepareSPMHD(system, config, system.rates)
        primitiveStatus = density.saveStatus()
        if config.imhd == 1:
            state.field.div_(state.densities[:, None])
        evaluateSPMHD(system, config, system.rates)
        if config.dim == 1 and not config.reflecting:
            launchFixed(state, system.rates)
        density.includeStatus(primitiveStatus)
        clock.evaluate()
        clock.observe(density.status, density.neighbors.status)
    return system
