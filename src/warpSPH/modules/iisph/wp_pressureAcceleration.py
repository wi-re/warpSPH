"""Linear IISPH pressure acceleration F(q), with q = p / rho0.
"""
from __future__ import annotations
from typing import Any, Optional
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from .contactPressure import computeIISPHContactPressure
from .wp_densityRate import computeIISPHDensityRate

if BACKEND == "warp":
    from ._warp_pressureAcceleration import _PRESSURE_ACCELERATION
else:
    scalar_t = float
    from .native.nt_projection import declaration
    _PRESSURE_ACCELERATION = declaration(3, (
        ExtraSpec("restVolumes", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("densityRatio", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("gradientSum", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("wallGradient", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("contactPressure", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("normalizedPressure", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("rowStart", ExtraKind.SCALAR, RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_pressureAcceleration
    return getattr(_warp_pressureAcceleration, name)


def computeIISPHPressureAccelerationWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    *,
    restVolumes: torch.Tensor,
    densityRatio: torch.Tensor,
    gradientSum: torch.Tensor,
    wallGradient: torch.Tensor,
    contactPressure: torch.Tensor,
    normalizedPressure: torch.Tensor,
    adjacency=None,
    referenceParticles=None,
) -> torch.Tensor:
    """Linear IISPH pressure acceleration F(q), with q = p / rho0."""
    ctx = SPHContext(
        query=queryParticles, properties=operationProperties, domain=domain,
        adjacency=adjacency, reference=referenceParticles,
    )
    from ...native import backend
    selected=_PRESSURE_ACCELERATION
    if backend()=='native':
        from .native.nt_projection import native_spec
        selected=native_spec(selected,3)
    return launchOperator(
        selected,ctx,
        restVolumes=restVolumes, densityRatio=densityRatio, gradientSum=gradientSum, wallGradient=wallGradient, contactPressure=contactPressure, normalizedPressure=normalizedPressure,
        rowStart=0,
    )


def computeIISPHPressureAcceleration(state, config, adjacency, normalizedPressure,
                                     restVolumes, densityRatio, gradientSum, wallGradient, *,
                                     contactPoints=None, contactAdjacency=None, contactDenominator=None):
    """Return F(q), excluding the prescribed gravity extension."""
    contactPressure = computeIISPHContactPressure(state, config, normalizedPressure, restVolumes,
        contactPoints, contactAdjacency, contactDenominator)
    return computeIISPHPressureAccelerationWarp(state, OperationProperties(kernel=config.kernel),
        config.domain, adjacency=adjacency, restVolumes=restVolumes, densityRatio=densityRatio,
        gradientSum=gradientSum, wallGradient=wallGradient,
        contactPressure=contactPressure, normalizedPressure=normalizedPressure)


def computeIISPHPressureOperator(state, config, adjacency, normalizedPressure,
                               restVolumes, densityRatio, gradientSum, wallGradient, *,
                               contactPoints=None, contactAdjacency=None, contactDenominator=None):
    """Return C F(q) without assembling a pressure matrix."""
    acceleration = computeIISPHPressureAcceleration(state, config, adjacency, normalizedPressure,
        restVolumes, densityRatio, gradientSum, wallGradient,
        contactPoints=contactPoints, contactAdjacency=contactAdjacency, contactDenominator=contactDenominator)
    return computeIISPHDensityRate(state, config, adjacency, acceleration, restVolumes, wallGradient)

