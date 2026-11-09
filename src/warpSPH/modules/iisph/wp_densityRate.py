"""Rest-volume continuity C(v); positive values indicate compression.
"""
from __future__ import annotations
from typing import Any, Optional
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND

if BACKEND == "warp":
    from ._warp_densityRate import _DENSITY_RATE
else:
    scalar_t = float
    from .native.nt_projection import declaration
    _DENSITY_RATE = declaration(2, (
        ExtraSpec("restVolumes", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("wallGradient", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("field", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("rowStart", ExtraKind.SCALAR, RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_densityRate
    return getattr(_warp_densityRate, name)


def computeIISPHDensityRateWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    *,
    restVolumes: torch.Tensor,
    wallGradient: torch.Tensor,
    field: torch.Tensor,
    adjacency=None,
    referenceParticles=None,
) -> torch.Tensor:
    """Rest-volume continuity C(v); positive values indicate compression."""
    ctx = SPHContext(
        query=queryParticles, properties=operationProperties, domain=domain,
        adjacency=adjacency, reference=referenceParticles,
    )
    from ...native import backend
    selected=_DENSITY_RATE
    if backend()=='native':
        from .native.nt_projection import native_spec
        selected=native_spec(selected,2)
    return launchOperator(
        selected,ctx,
        restVolumes=restVolumes, wallGradient=wallGradient, field=field,
        rowStart=0,
    )


def computeIISPHDensityRate(state, config, adjacency, field, restVolumes, wallGradient):
    """Return C(field), including the static wall gradient; positive is compression."""
    return computeIISPHDensityRateWarp(state, OperationProperties(kernel=config.kernel),
        config.domain, adjacency=adjacency,
        restVolumes=restVolumes, wallGradient=wallGradient, field=field)

