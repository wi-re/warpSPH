"""Periodic fixed-support SPMHD stage for explicit Butcher integration."""
import torch
from warpSPHCore.profiling import record_function

from ...modules.eos import idealGasEOS
from ...modules.spmhd import (clean, fastBound, induction, refreshDensity,
                              stressAcceleration, tensileAcceleration)
from ...modules.spmhd.dissipation import shockDissipation, thermalConduction
from ...systems.spmhd import SPMHDUpdate


def spmhdStep(system, dt, config, schemeConfig, verbose=False):
    s = system.state
    with record_function('[warpSPH] - [SPMHD] summation and EOS'):
        volume = refreshDensity(system, config, volumeDensity=schemeConfig.volumeDensity,
                                volumeExponent=schemeConfig.volumeExponent)
        _, _, pressure, sound = idealGasEOS(None, s.internalEnergies, None,
                                            s.densities, schemeConfig.gamma)
    with record_function('[warpSPH] - [SPMHD] stress and induction'):
        dv = stressAcceleration(system, config, pressure, schemeConfig.mu,
                                referencePressure=schemeConfig.referencePressure,
                                referenceField=schemeConfig.referenceField, volumeConstraint=volume)
        if schemeConfig.tensileCorrection:
            dv = dv + tensileAcceleration(system, config, schemeConfig)
        dq, divV = induction(system, config, volumeConstraint=volume)
        du = -pressure * divV / s.densities
    dphi = torch.zeros_like(s.cleaning)
    dissipative = schemeConfig.alphaViscosity or schemeConfig.alphaResistivity
    if dissipative or schemeConfig.cleaningSigma is not None:
        speed = fastBound(s, sound, schemeConfig.mu)
    if dissipative:
        with record_function('[warpSPH] - [SPMHD] shock dissipation'):
            shock = shockDissipation(s, config, schemeConfig, system.adjacency, speed)
            dv = dv + shock.acceleration
            dq = dq + shock.induction
            du = du + shock.viscousHeating + shock.resistiveHeating
    if schemeConfig.alphaConductivity:
        with record_function('[warpSPH] - [SPMHD] thermal conduction'):
            du = du + thermalConduction(s, config, schemeConfig, system.adjacency, pressure)
    if schemeConfig.cleaningSigma is not None:
        with record_function('[warpSPH] - [SPMHD] constrained cleaning'):
            correction, dphi = clean(system, config, speed, divV, schemeConfig.cleaningSigma)
            dq = dq + correction
    return SPMHDUpdate(s.velocities[:, :config.dim], dv, du, dq, dphi), system.adjacency
