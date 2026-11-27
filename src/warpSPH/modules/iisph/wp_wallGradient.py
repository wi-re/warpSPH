"""Solid contribution G_i = sum_solid V_j grad W_ij.
"""
from __future__ import annotations
from typing import Any, Optional
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND

if BACKEND == "warp":
    from ._warp_wallGradient import _WALL_GRADIENT
else:
    scalar_t = float
    from .native.nt_projection import declaration
    _WALL_GRADIENT = declaration(1, (
        ExtraSpec("restVolumes", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("rowStart", ExtraKind.SCALAR, RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_wallGradient
    return getattr(_warp_wallGradient, name)


def computeIISPHWallGradientWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    *,
    restVolumes: torch.Tensor,
    adjacency=None,
    referenceParticles=None,
) -> torch.Tensor:
    """Solid contribution G_i = sum_solid V_j grad W_ij."""
    ctx = SPHContext(
        query=queryParticles, properties=operationProperties, domain=domain,
        adjacency=adjacency, reference=referenceParticles,
    )
    from ...native import backend
    selected=_WALL_GRADIENT
    if backend()=='native':
        from .native.nt_projection import native_spec
        selected=native_spec(selected,1)
    return launchOperator(
        selected,ctx,
        restVolumes=restVolumes,
        rowStart=0,
    )


def computeIISPHWallGradient(state, config, adjacency, restVolumes, *, boundaryIntegrals=None, massFactor=1.0):
    """Return the sampled solid gradient sum or the scaled analytic integral."""
    from ..analyticBoundary.fluxbridgeDevice import FluxBridgeWall
    if isinstance(boundaryIntegrals, FluxBridgeWall):
        return boundaryIntegrals.gradient(massFactor)
    if boundaryIntegrals is not None:
        return massFactor * boundaryIntegrals.out['G'].sum(0).to(state.positions)
    return computeIISPHWallGradientWarp(state, OperationProperties(kernel=config.kernel),
        config.domain, adjacency=adjacency, restVolumes=restVolumes)

