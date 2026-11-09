"""Independent diagonal contribution diag(C F_contact), without dt squared.
"""
from __future__ import annotations
from typing import Any, Optional
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND

if BACKEND == "warp":
    from ._warp_contactPressureDiagonal import _CONTACT_PRESSURE_DIAGONAL
else:
    scalar_t = float
    from .native.nt_projection import declaration
    _CONTACT_PRESSURE_DIAGONAL = declaration(5, (
        ExtraSpec("restVolumes", ExtraKind.TENSOR),
        ExtraSpec("wallGradient", ExtraKind.TENSOR),
        ExtraSpec("gradientSum", ExtraKind.TENSOR),
        ExtraSpec("contactPoints", ExtraKind.TENSOR),
        ExtraSpec("denominator", ExtraKind.TENSOR),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_contactPressureDiagonal
    return getattr(_warp_contactPressureDiagonal, name)


def computeIISPHContactPressureDiagonalWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    *,
    restVolumes: torch.Tensor,
    wallGradient: torch.Tensor,
    gradientSum: torch.Tensor,
    contactPoints: torch.Tensor,
    denominator: torch.Tensor,
    adjacency=None,
    referenceParticles=None,
) -> torch.Tensor:
    """Independent diagonal contribution diag(C F_contact), without dt squared."""
    ctx = SPHContext(
        query=queryParticles, properties=operationProperties, domain=domain,
        adjacency=adjacency, reference=referenceParticles,
    )
    from ...native import backend
    selected=_CONTACT_PRESSURE_DIAGONAL
    if backend()=='native':
        from .native.nt_projection import native_spec
        selected=native_spec(selected,5)
    return launchOperator(
        selected,ctx,**({"rowStart":0} if backend()=="native" else {}),
        restVolumes=restVolumes, wallGradient=wallGradient, gradientSum=gradientSum, contactPoints=contactPoints, denominator=denominator,
    )


def computeIISPHContactPressureDiagonal(state, config, adjacency, restVolumes,
                                      wallGradient, gradientSum, contactPoints, contactDenominator):
    """Return diag(C F_contact) independently of the base diagonal."""
    return computeIISPHContactPressureDiagonalWarp(state, OperationProperties(kernel=config.kernel),
        config.domain, adjacency=adjacency, restVolumes=restVolumes,
        wallGradient=wallGradient, gradientSum=gradientSum,
        contactPoints=contactPoints, denominator=contactDenominator)

