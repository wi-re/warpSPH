"""Total self-pressure gradient c_i = sum_fluid V_j grad W_ij + G_i.
"""
from __future__ import annotations
from typing import Any, Optional
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND

if BACKEND == "warp":
    from ._warp_gradientSum import _GRADIENT_SUM
else:
    scalar_t = float
    from .native.nt_projection import declaration
    _GRADIENT_SUM = declaration(0, (
        ExtraSpec("restVolumes", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("wallGradient", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("rowStart", ExtraKind.SCALAR, RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_gradientSum
    return getattr(_warp_gradientSum, name)


def computeIISPHGradientSumWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    *,
    restVolumes: torch.Tensor,
    wallGradient: torch.Tensor,
    adjacency=None,
    referenceParticles=None,
) -> torch.Tensor:
    """Total self-pressure gradient c_i = sum_fluid V_j grad W_ij + G_i."""
    ctx = SPHContext(
        query=queryParticles, properties=operationProperties, domain=domain,
        adjacency=adjacency, reference=referenceParticles,
    )
    from ...native import backend
    selected=_GRADIENT_SUM
    if backend()=='native':
        from .native.nt_projection import native_spec
        selected=native_spec(selected,0)
    return launchOperator(
        selected,ctx,
        restVolumes=restVolumes, wallGradient=wallGradient,
        rowStart=0,
    )


def computeIISPHGradientSum(state, config, adjacency, restVolumes, wallGradient):
    """Return c_i = sum_fluid V_j grad W_ij + G_i without modifying G."""
    return computeIISPHGradientSumWarp(state, OperationProperties(kernel=config.kernel),
        config.domain, adjacency=adjacency, restVolumes=restVolumes, wallGradient=wallGradient)

