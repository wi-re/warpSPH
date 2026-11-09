"""Known pressure acceleration from gravity extended into sampled solids.
"""
from __future__ import annotations
from typing import Any, Optional
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND

if BACKEND == "warp":
    from ._warp_sampledGravity import _SAMPLED_GRAVITY
else:
    scalar_t = float
    from .native.nt_projection import declaration
    _SAMPLED_GRAVITY = declaration(6, (
        ExtraSpec("restVolumes", ExtraKind.TENSOR),
        ExtraSpec("contactPoints", ExtraKind.TENSOR),
        ExtraSpec("gravity", ExtraKind.TENSOR),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_sampledGravity
    return getattr(_warp_sampledGravity, name)


def computeIISPHSampledGravityWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    *,
    restVolumes: torch.Tensor,
    contactPoints: torch.Tensor,
    gravity: torch.Tensor,
    adjacency=None,
    referenceParticles=None,
) -> torch.Tensor:
    """Known pressure acceleration from gravity extended into sampled solids."""
    ctx = SPHContext(
        query=queryParticles, properties=operationProperties, domain=domain,
        adjacency=adjacency, reference=referenceParticles,
    )
    from ...native import backend
    selected=_SAMPLED_GRAVITY
    if backend()=='native':
        from .native.nt_projection import native_spec
        selected=native_spec(selected,6)
    return launchOperator(
        selected,ctx,**({"rowStart":0} if backend()=="native" else {}),
        restVolumes=restVolumes, contactPoints=contactPoints, gravity=gravity,
    )

