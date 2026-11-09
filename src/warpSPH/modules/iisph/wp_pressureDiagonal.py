"""Base diagonal of continuity composed with pressure acceleration, without dt squared.
"""
from __future__ import annotations
from typing import Any, Optional
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND

if BACKEND == "warp":
    from ._warp_pressureDiagonal import _PRESSURE_DIAGONAL
else:
    scalar_t = float
    from .native.nt_projection import declaration
    _PRESSURE_DIAGONAL = declaration(4, (
        ExtraSpec("restVolumes", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("densityRatio", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("gradientSum", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("rowStart", ExtraKind.SCALAR, RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_pressureDiagonal
    return getattr(_warp_pressureDiagonal, name)


def computeIISPHPressureDiagonalWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    *,
    restVolumes: torch.Tensor,
    densityRatio: torch.Tensor,
    gradientSum: torch.Tensor,
    adjacency=None,
    referenceParticles=None,
) -> torch.Tensor:
    """Base diagonal of continuity composed with pressure acceleration, without dt squared."""
    ctx = SPHContext(
        query=queryParticles, properties=operationProperties, domain=domain,
        adjacency=adjacency, reference=referenceParticles,
    )
    from ...native import backend
    selected=_PRESSURE_DIAGONAL
    if backend()=='native':
        from .native.nt_projection import native_spec
        selected=native_spec(selected,4)
    return launchOperator(
        selected,ctx,
        restVolumes=restVolumes, densityRatio=densityRatio, gradientSum=gradientSum,
        rowStart=0,
    )


def computeIISPHPressureDiagonal(state, config, adjacency, restVolumes, densityRatio, gradientSum):
    """Return the base pressure diagonal, without contact pressure or dt squared."""
    return computeIISPHPressureDiagonalWarp(state, OperationProperties(kernel=config.kernel),
        config.domain, adjacency=adjacency, restVolumes=restVolumes,
        densityRatio=densityRatio, gradientSum=gradientSum)

