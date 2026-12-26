"""Allocate the experimental SPMHD system and prepare the initial derivative."""

from dataclasses import dataclass

import torch
import warp as wp
from warpSPHCore.type_config import get_torch_precision

from ..configurations.spmhd import spmhdDomain
from ..modules.eos.idealGas import idealGasEOS, idealGasPressure
from ..modules.spmhd.boundaries import launchFixed
from ..modules.spmhd.density import SPMHDDensity
from ..sample.spmhd import sampleSPMHD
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
    names = ('supports', 'masses', 'densities', 'internalEnergies', 'viscosity', 'resistivity',
             'cleaning', 'smoothingLengths', 'omega', 'kinds', 'fixedParent')
    if config.iavlimu:
        names += ('conductivity',)
    for name in names:
        value = getattr(state, name)
        expectedType = torch.int32 if name in ('kinds', 'fixedParent') else dtype
        if value.shape != (n,) or value.device != device or value.dtype != expectedType or not value.is_contiguous():
            raise ValueError(f'{name} must be contiguous {expectedType} on {device}, shape {(n,)}')


def _initializeRates(system, config):
    # The release calls derivs at the end of primitive2conservative.
    state, density = system.state, system.workspace.density
    prepareSPMHD(system, config, system.rates)
    primitiveStatus = density.saveStatus()
    if config.imhd == 1:
        state.field.div_(state.densities[:, None])
    if config.phantom:
        # initial.F90 seeds the acceleration for the Cullen–Dehnen target.
        system.rates.dvdt.zero_()
        evaluateSPMHD(system, config, system.rates)
        density.includeStatus(primitiveStatus)
        primitiveStatus = density.saveStatus()
    evaluateSPMHD(system, config, system.rates)
    density.includeStatus(primitiveStatus)
    if config.phantom:
        torch.maximum(state.viscosity, system.rates.viscosityTarget, out=state.viscosity)


def initializeSPMHD(state, config, *, maxSupport, neighborsPerParticle=128, initialPressure=None,
                    boundedCandidates=False, domain=None):
    """Convert primitive B and evaluate rates, optionally seeding scalar or particle pressures."""
    if state.fixedParent is None:
        state.fixedParent = torch.full_like(state.kinds, -1)
    if config.iavlimu and state.conductivity is None:
        state.conductivity = torch.full_like(state.internalEnergies, config.alphaUMin)
    _validate(state, config)
    x = state.positions
    if domain is None:
        domain = spmhdDomain(config, device=x.device, dtype=x.dtype)
    def intFlag(value=0):
        return x.new_full((1,), value, dtype=torch.int32)

    system = SPMHDSystem(state=state, domain=domain, rates=SPMHDUpdate.allocate(state),
                         schemeConfig=config,
                         t=x.new_zeros(1), dt=x.new_zeros(1), lastDt=x.new_zeros(1),
                         step=intFlag(), outputIndex=intFlag(), outputDue=intFlag(1), finished=intFlag(),
                         running=intFlag(1), decision=x.new_empty(len(DECISION_FIELDS)))
    wp.init()
    with forkedStream({}, 'SPMHD startup', device=x.device):
        stream = wp.get_stream(str(x.device))
        for module in ('boundaries', 'rates'):
            wp.load_module(f'warpSPH.modules.spmhd.{module}', device=stream.device)
        density = SPMHDDensity(state, config, maxSupport=maxSupport, neighborsPerParticle=neighborsPerParticle,
                               boundedCandidates=boundedCandidates, domain=domain)
        clock = SPMHDTimestep(system, config)
        system.workspace = SPMHDWorkspace(SPMHDUpdate.allocate(state), density, clock)
        system.adjacency = density.neighbors.adjacency

        if initialPressure is not None:
            # setup_rotor2D_mhd performs a full conversion before resetting
            # the thermal energy. The ordinary startup repeats that conversion.
            _initializeRates(system, config)
            setupStatus = density.saveStatus()
            rho = state.densities
            if config.imhd == 1:
                state.field.mul_(rho[:, None])
            pressure = initialPressure if torch.is_tensor(initialPressure) else torch.full_like(rho, initialPressure)
            _, energy, _, _ = idealGasEOS(None, None, pressure, rho, config.gamma)
            state.internalEnergies.copy_(energy)
            state.smoothingLengths.copy_(config.hfact * (state.masses/rho)**(1./config.dim))
            state.supports.copy_(config.radius * state.smoothingLengths)
        _initializeRates(system, config)
        if initialPressure is not None:
            density.includeStatus(setupStatus)
        if config.hasFixed:
            launchFixed(state, system.rates)
        clock.evaluate()
        clock.observe(density.status, density.neighbors.status)
    return system


def buildSPMHD(config, *, device='cuda', boundedCandidates=True, domain=None):
    """Sample a preset and prepare its release startup state."""
    state = sampleSPMHD(config, device=device)
    # This bounds cell width, not physical support. Any violation stops the run.
    if config.phantom:
        return initializeSPMHD(state, config, maxSupport=3.25*config.psep, neighborsPerParticle=256,
                               boundedCandidates=boundedCandidates, domain=domain)
    width = {'mstable': 4.5, 'morstang': 6., 'mrotor': 4., 'mblast': 6., 'msheet': 6., 'jadvect': 4.5, 'kh': 4.5,
             'mshk1': 26., 'mshk3': 5., 'mshk7': 5., 'mshk1-2d': 8.}
    # The archived unstable wave expands beyond 6.26 spacings in the
    # reference. Reserve room for rarefaction without clipping physical h.
    if config.case == 'mstable' and config.imagforce == 3 and config.equilibriumBeta is None:
        width['mstable'] = 9.
    pressure = 1. if config.case == 'mrotor' else None
    if config.case in ('mblast', 'kh', 'msheet'):
        pressure = idealGasPressure(state.densities, state.internalEnergies, config.gamma)
    return initializeSPMHD(state, config, maxSupport=width[config.case]*config.psep, initialPressure=pressure,
                           domain=domain)
