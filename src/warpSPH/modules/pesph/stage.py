"""Shared support/thermodynamic refresh for RHS stages and accepted states."""

import torch

from ...enumTypes import PESPHVariant, AdaptiveSupportScheme
from ...rigidBody.elements import hasElementBodies
from ...utils.support import volumeToSupport
from warpSPHCore.util.latticeDensity import latticeDensityFactor
from ...systems.pesph import pesphStateType
from ..adaptiveSupport import solveStageSupport
from .operators import computePressureState, computeNumberDensityConstraint
from .thermodynamics import requirePositive
from .chunked import checkPESPHChunks, pesphInputs


def preparePESPHSupport(system, config, schemeConfig, *, solveSupport=True):
    state = system.state
    if not hasElementBodies(state):
        if solveSupport:
            solveStageSupport(system, state, config, schemeConfig,
                              numberDensitySums=computeNumberDensityConstraint)
        return None

    from warpSPHCore import buildVerletList
    from ..adaptiveSupport.optimalSupportOwen import imageSearchState
    from ..compressibleWall.crkIncident import prepareCRKWalls

    if not solveSupport:
        return prepareCRKWalls(system, config, reflected=True, searchSupports=state.supports)

    continuation = None

    def buildList(particles, *, domain, **options):
        nonlocal continuation
        continuation = prepareCRKWalls(system, config, reflected=True, searchSupports=particles.supports)
        return buildVerletList(imageSearchState(particles, domain, continuation), domain=domain, **options)

    def numberDensitySums(particles, config, adjacency):
        return computeNumberDensityConstraint(particles, config, adjacency, continuation=continuation)

    # A Newton trial needs element and gas candidates at its actual support.
    # The gas list alone cannot certify the element envelope during a trial.
    fixedSupport = schemeConfig.adaptiveSupportScheme is AdaptiveSupportScheme.NoScheme
    solveStageSupport(system, state, config, schemeConfig, listBuilder=buildList,
                      numberDensitySums=numberDensitySums, validateOnce=fixedSupport)
    return continuation


def refreshPESPHState(system, config, schemeConfig, *, solveSupport=True):
    return refreshPESPHStage(system, config, schemeConfig, solveSupport=solveSupport)[0]


def refreshPESPHStage(system, config, schemeConfig, *, solveSupport=True, continuation=None):
    """Refresh derived fields without replacing the authoritative E or A."""
    checkPESPHChunks(system, config, schemeConfig)
    state = system.state
    def validate():
        schemeConfig.validate(config)
        if not isinstance(state, pesphStateType(schemeConfig.variant)):
            raise ValueError('PESPH state type does not match the configured variant')
        expected = 'energy' if schemeConfig.variant is PESPHVariant.PressureEnergy else 'entropy'
        if state.thermodynamicVariable != expected:
            raise ValueError('PESPH checkpoint thermodynamic variable does not match the configured variant')
        requirePositive(state.supports, 'supports')
        torch._assert_async(torch.all(state.kinds == 0), 'PESPH requires gas particle rows')
    pesphInputs(system.adjacency, validate)
    if continuation is None:
        continuation = preparePESPHSupport(system, config, schemeConfig, solveSupport=solveSupport)
    pressure = computePressureState(state, config, schemeConfig, system.adjacency, continuation=continuation)
    if schemeConfig.adaptiveSupportScheme is AdaptiveSupportScheme.NumberDensity:
        # The shared support Newton solve uses the uncalibrated kernel. A
        # constant lattice normalization in pressure sums changes the target
        # n*h^d by that constant; it must not be mistaken for nonconvergence.
        n = pressure.sums.numberDensity
        if getattr(config, 'calibrateNormalization', False):
            n = n / latticeDensityFactor(config.kernel, float(config.n_h), int(config.dim))
        target = volumeToSupport(1/n, config.targetNeighbors, config.dim)
        residual = (state.supports-target).abs()/state.supports
        tolerance = max(schemeConfig.adaptiveSupportThreshold, 32*torch.finfo(n.dtype).eps)
        torch._assert_async(torch.all(torch.isfinite(residual) & (residual <= tolerance)),
            'PESPH number-density support constraint did not converge; increase the iteration budget or fix the neighbourhood')
    state.densities = pressure.sums.massDensity
    state.internalEnergies = pressure.internalEnergies
    state.pressures = pressure.pressures
    state.soundspeeds = pressure.soundspeeds
    if schemeConfig.variant is PESPHVariant.PressureEntropy:
        state.totalEnergies = state.masses * (pressure.internalEnergies + 0.5*state.velocities.square().sum(-1))
    else:
        state.entropies = pressure.pressures / pressure.thermodynamicDensity.pow(schemeConfig.gamma)
    return pressure, continuation
