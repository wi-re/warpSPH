"""Shared pressure-volume RHS: dissipative energy SPH and adiabatic entropy SPH."""

import torch
from warpSPHCore.profiling import record_function

from ...enumTypes import PESPHVariant
from ...modules.pesph import computePressureForce
from ...modules.pesph.stage import refreshPESPHStage
from ...modules.pesph.chunked import checkPESPHChunks
from ...systems.pesph import PESPHSystemUpdate, PESPHWallUpdate
from ...modules.boundaryConditions import computeForcing, enforceUpdates
from ...modules.pesph.boundaries import applyPESPHDirichlet
from ...modules.dissipation.rates import computeDissipationRates


def pesphConservativeStep(system, dt, config, schemeConfig, verbose=False):
    if schemeConfig.boundaryConditions:
        raise ValueError('The conservative PESPH prototype does not implement boundary conditions or forcing')
    return _step(system, dt, config, schemeConfig, dissipative=False)


def pesphStep(system, dt, config, schemeConfig, verbose=False):
    return _step(system, dt, config, schemeConfig, dissipative=schemeConfig.dissipation)


def _step(system, dt, config, schemeConfig, *, dissipative):
    checkPESPHChunks(system, config, schemeConfig, dt)
    for bc in schemeConfig.boundaryConditions:
        if set(bc.updateFunctions or {}) - {'dxdt', 'dvdt'}:
            raise ValueError('PESPH driven bands support position/velocity derivative overrides only')
    with record_function('[PESPH] support and thermodynamics'):
        pressure, continuation = refreshPESPHStage(system, config, schemeConfig)
        if applyPESPHDirichlet(system, dt, config, schemeConfig, pressure):
            pressure, continuation = refreshPESPHStage(system, config, schemeConfig, solveSupport=False)
    with record_function('[PESPH] pressure pair'):
        acceleration, thermalWork = computePressureForce(system.state, pressure, config, system.adjacency)
    state = system.state
    pressureAcceleration = acceleration
    if continuation is not None:
        from ...modules.compressibleWall.crkTraction import evaluateWallTraction
        from ...modules.pesph.operators import computeUnitPressureForce
        unitForce = (computeUnitPressureForce(state, pressure, config, system.adjacency)
                     if config.domain.dim == 1 else None)
        wallAcceleration, _, wallPower, boundary, loads = evaluateWallTraction(
            system, config, schemeConfig, continuation, unitForce, density=pressure.thermodynamicDensity)
        pressureAcceleration = pressureAcceleration + wallAcceleration
    heating = torch.zeros_like(thermalWork)
    energyGradient = conductivityEnergies = None
    if schemeConfig.entropyHeating == 'NonlocalThermal':
        from ...modules.pesph.entropyHeating import entropyEnergyGradient, entropyTemperature
        with record_function('[PESPH] entropy thermodynamics'):
            energyGradient = entropyEnergyGradient(state, pressure, config, schemeConfig.gamma, system.adjacency)
            conductivityEnergies = entropyTemperature(state, energyGradient)
    if dissipative:
        with record_function('[PESPH] dissipation'):
            rates = computeDissipationRates(state, dt, config, schemeConfig, system.adjacency, pressureAcceleration,
                                           conductivityEnergies=conductivityEnergies)
        acceleration = acceleration + rates.acceleration
        heating = rates.heating
    with record_function('[PESPH] forcing and energy'):
        force = computeForcing(system, dt, system.t, config, schemeConfig)
        acceleration = acceleration + force/state.masses[:, None]
        # Include viscous heat, conductivity, switch heat AND external work.
        specificEnergyRate = (state.velocities*acceleration).sum(-1) + thermalWork + heating
        if continuation is not None:
            acceleration = acceleration + wallAcceleration
            specificEnergyRate = specificEnergyRate + wallPower
        energyRate = state.masses * specificEnergyRate
    entropyRate = None
    if schemeConfig.variant is PESPHVariant.PressureEntropy:
        from ...modules.pesph.entropyHeating import entropyHeatingRate
        with record_function('[PESPH] entropy update'):
            entropyRate = entropyHeatingRate(state, pressure, heating, config, schemeConfig, system.adjacency,
                                            energyGradient=energyGradient)
    updateType = PESPHSystemUpdate if continuation is None else PESPHWallUpdate
    update = updateType(dxdt=state.velocities.clone(), dvdt=acceleration.clone(),
                        dEdt=energyRate, dAdt=entropyRate)
    enforceUpdates(update, system, dt, system.t, config, schemeConfig)
    update.dEdt = update.dEdt + state.masses*(state.velocities*(update.dvdt-acceleration)).sum(-1)
    if continuation is not None:
        from ...rigidBody.update import bodyRates
        update.dBodyPoses, update.dBodyVelocities = bodyRates(state)
        return update, system.adjacency, state, boundary, loads
    return update, system.adjacency, state
