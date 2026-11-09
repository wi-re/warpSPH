"""Barecasco cover vector C_i = sum_j unit(x_i - x_j) over the neighbours j != i within the support, the RAW sum of the first pass of warpSPH's `wp_barecasco.py` (which returns only the normalised vector and
the decision): a boundary representation adds its own cover contribution (an exact integral over the solid, or a wall-particle sum) to this partial sum before the direction is taken.  Neighbour count of the same
set: `countNeighbors - 1` (warpSPH `modules/util`).
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['computeBarecascoCoverWarp']

if BACKEND == "warp":
    from ._warp_barecascoCover import _COMPUTEBARECASCOCOVER
    from warp import int32 as _hostInt, bool as _hostBool
else:
    scalar_t = float
    _hostInt, _hostBool = int, bool
    from .native.nt_surface import declaration
    _COMPUTEBARECASCOCOVER = declaration(0, (
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_barecascoCover
    return getattr(_warp_barecascoCover, name)


def computeBarecascoCoverWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("warpSPH[computeBarecascoCover]"):
        referenceParticles = referenceParticles if referenceParticles is not None else queryParticles
        with record_function("warpSPH[computeBarecascoCover] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _COMPUTEBARECASCOCOVER
            if backend() == 'native':
                from .native.nt_surface import native_spec
                selected = native_spec(selected, 0)
            return launchOperator(selected, ctx, **({'rowStart': 0} if backend() == 'native' else {}))
