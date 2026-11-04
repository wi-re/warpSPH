"""Weakly-compressible pressure closures (Tait-family and related) and the
`weaklyCompressibleEOS` dispatcher that reads `schemeConfig.fluid.eosType`
to pick one.

All closures return zero pressure at `rho == rho0`. `weaklyCompressibleEOS`
reads density straight off `particleState.densities`, unclamped, on purpose:
a commented-out `torch.clamp(..., min=0.8)` above it is a deliberately
disabled guard, per the user (2026-08-15) — non-physical densities are meant
to blow up rather than be silently masked, so they get caught instead of
hidden.
"""

from ...enumTypes import *
from torch.profiler import profile, ProfilerActivity
from warpSPHCore.profiling import record_function
import torch

__all__ = ['weaklyCompressibleEOS']

def _powerDensityIncrement(rho, rho0: float, exponent: float, densityPerturbation=None):
    """(rho/rho0)**exponent - 1 without losing the near-rest signal.

    The original power expression remains the continuation away from rest,
    including its behavior for zero/negative densities. Sanitize the inactive
    logarithm branch so it cannot poison otherwise valid AD inputs.
    """
    delta = ((rho - rho0) if densityPerturbation is None else densityPerturbation) / rho0
    near = delta.abs() < 0.5
    small = torch.where(near, delta, torch.zeros_like(delta))
    centered = torch.expm1(exponent * torch.log1p(small))
    return torch.where(near, centered, (rho / rho0)**exponent - 1)


def stiffTaitEOS(rho, rho0: float, c_s: float, polytropicExponent: float, *, densityPerturbation=None):

    return rho0 * c_s**2 / polytropicExponent * _powerDensityIncrement(rho, rho0, polytropicExponent, densityPerturbation)

def TaitEOS(rho, rho0: float, kappa: float, *, densityPerturbation=None):
    return kappa * ((rho - rho0) if densityPerturbation is None else densityPerturbation)

def isoThermalEOS(rho, rho0: float, c_s: float, *, densityPerturbation=None):
    return c_s**2 * ((rho - rho0) if densityPerturbation is None else densityPerturbation)

def polytropicEOS(rho, polytropicExponent : float, kappa : float):
    return kappa * (rho)**polytropicExponent

def murnaghanEOS(rho, rho0: float, kappa: float, exponent: float, *, densityPerturbation=None):
    return kappa / exponent * _powerDensityIncrement(rho, rho0, exponent, densityPerturbation)


def weaklyCompressibleEOS(particleState, schemeConfig, *, densityPerturbation=None):
    """Pressure from stored density or an RHS-local derived density offset.

    English2025 may supply the offset before its addition to rest density
    loses small pressure signals. This argument is not integrator state.
    """
    with record_function("[warpSPH] - weaklyCompressibleEOS"):
        rho0 = schemeConfig.fluid.restDensity
        c_s = schemeConfig.fluid.fixedSoundSpeed
        
        eosType = schemeConfig.fluid.eosType
        kappa = schemeConfig.fluid.kappa
        polytropicExponent = schemeConfig.fluid.polytropicExponent

        # rho = torch.clamp(particleState.densities, min=0.8)  # rough attempt at clamping against instabilities; left disabled on purpose -- non-physical densities should blow up rather than be silently masked, so they get caught instead. This is where you'd clamp it if that's ever actually wanted.
        rho = particleState.densities
        if densityPerturbation is not None:
            if (densityPerturbation.shape != rho.shape or
                    densityPerturbation.dtype != rho.dtype or
                    densityPerturbation.device != rho.device):
                raise ValueError('densityPerturbation must match density shape, dtype and device')

        # Uniform background pressure (docs/historic_plans/WCSPH_SHIFTING_PLAN.md 2a): p <- p_EOS + p_b.
        # Default 0.0, so this is inert unless a case sets it.
        p_b = getattr(schemeConfig.fluid, 'backgroundPressure', 0.0)

        if eosType == EquationOfState.stiffTait:
            return stiffTaitEOS(rho, rho0, c_s, polytropicExponent, densityPerturbation=densityPerturbation) + p_b
        elif eosType == EquationOfState.Tait:
            return TaitEOS(rho, rho0, kappa, densityPerturbation=densityPerturbation) + p_b
        elif eosType == EquationOfState.isoThermal:
            return isoThermalEOS(rho, rho0, c_s, densityPerturbation=densityPerturbation) + p_b
        elif eosType == EquationOfState.Polytropic:
            return polytropicEOS(rho, polytropicExponent, kappa) + p_b
        elif eosType == EquationOfState.Murnaghan:
            return murnaghanEOS(rho, rho0, kappa, polytropicExponent, densityPerturbation=densityPerturbation) + p_b
        else:
            raise ValueError('EOS type not recognized')
