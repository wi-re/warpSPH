"""Second pass of the Barecasco detector as a PARTIAL SUM: the number of neighbours j != i within the support whose direction x_j - x_i lies within `halfAngle` of the axis `coverAxes[i]`
(acos(-unit(x_i - x_j) . c_i) <= halfAngle; `c_i` the normalised cover vector).  warpSPH's `wp_barecasco.py` takes the decision inside the kernel; a boundary representation adds the area of its solid in the same
wedge to this count before the threshold test.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['computeBarecascoConeCountWarp']

if BACKEND == "warp":
    from ._warp_barecascoCone import _COMPUTEBARECASCOCONECOUNT
    from warp import int32 as _hostInt, bool as _hostBool
else:
    scalar_t = float
    _hostInt, _hostBool = int, bool
    from .native.nt_surface import declaration
    _COMPUTEBARECASCOCONECOUNT = declaration(1, (
        ExtraSpec("coverAxes", ExtraKind.TENSOR),
        ExtraSpec("halfAngle", ExtraKind.SCALAR),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_barecascoCone
    return getattr(_warp_barecascoCone, name)


def computeBarecascoConeCountWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    coverAxes: torch.Tensor,
    halfAngle: float,
    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("warpSPH[computeBarecascoConeCount]"):
        referenceParticles = referenceParticles if referenceParticles is not None else queryParticles
        with record_function("warpSPH[computeBarecascoConeCount] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _COMPUTEBARECASCOCONECOUNT
            if backend() == 'native':
                from .native.nt_surface import native_spec
                selected = native_spec(selected, 1)
            return launchOperator(selected, ctx, **({'rowStart': 0} if backend() == 'native' else {}), coverAxes=coverAxes, halfAngle=scalar_t(halfAngle))
