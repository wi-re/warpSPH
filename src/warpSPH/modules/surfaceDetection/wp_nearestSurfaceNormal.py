"""Warp kernel for Michel et al. 2022 (`literature/michel2022`) Eq. (47): the
"inherited normal" `n_tilde_i` used by the free-surface PST projection
(`modules.shifting.wrapper`'s `ShiftingProjectionScheme.michel2022` branch,
Eq. 48) and by the linear beta decay (`PST_ALE_PLAN.md` Part 2.3/5.1). A
free-surface particle (`freeSurfaceMask[i] > 0.5`, the *raw*, undilated mask --
not the dilated vicinity set) uses its own normal and `d_i^FS = 0`; any other
particle inherits the normal of, and its distance to, its *nearest*
free-surface-particle neighbor (searched within kernel support only -- a
particle with no free-surface neighbor in support returns the `NOT_FOUND`
sentinel distance, `1e30`, which every caller treats as "interior", never
`inf`, to keep every downstream arithmetic op finite).

Same two-pass split as `modules.shockCapturing.wp_vsig` /
`modules.shifting.wp_michelUChar`, with the argmin variant: a forward-only
pass (`computeNearestSurfaceNormal_Func_i_argmin`) finds the nearest
qualifying neighbor's *index* via a loop-carried `wp.min`-style reassignment
(never differentiated -- only the winning int index crosses the loop
boundary), then `computeNearestSurfaceNormal_valueAt` recomputes the actual
distance and gathers the normal for that one index, outside any loop.
`computeNearestSurfaceNormalWarp` is the torch-facing entry point, returning
`(d_FS, n_tilde)`.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['computeNearestSurfaceNormalWarp']

if BACKEND == "warp":
    from ._warp_nearestSurfaceNormal import _NEAREST_SURFACE_NORMAL
    from warp import int32 as _hostInt, bool as _hostBool
else:
    scalar_t = float
    _hostInt, _hostBool = int, bool
    from .native.nt_surface import declaration
    _NEAREST_SURFACE_NORMAL = declaration(5, (
        ExtraSpec("queryFreeSurfaceMask", ExtraKind.TENSOR),
        ExtraSpec("referenceFreeSurfaceMask", ExtraKind.TENSOR),
        ExtraSpec("queryNormals", ExtraKind.TENSOR),
        ExtraSpec("referenceNormals", ExtraKind.TENSOR),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_nearestSurfaceNormal
    return getattr(_warp_nearestSurfaceNormal, name)


def computeNearestSurfaceNormalWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    freeSurfaceMask: torch.Tensor,
    normals: torch.Tensor,

    referenceFreeSurfaceMask: Optional[torch.Tensor] = None,
    referenceNormals: Optional[torch.Tensor] = None,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    referenceParticles = referenceParticles if referenceParticles is not None else queryParticles
    referenceFreeSurfaceMask = referenceFreeSurfaceMask if referenceFreeSurfaceMask is not None else freeSurfaceMask
    referenceNormals = referenceNormals if referenceNormals is not None else normals

    with record_function("warpSPH[computeNearestSurfaceNormal]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=referenceParticles,
            corrections=Corrections(
                volumes=(queryVolumes, referenceVolumes),
                crk=crkState, gradH=gradHState, renorm=renormalizationState,
            ),
        )
        from ...native import backend
        selected = _NEAREST_SURFACE_NORMAL
        if backend() == 'native':
            from .native.nt_surface import native_spec
            selected = native_spec(selected, 5)
        return launchOperator(
            selected, ctx, **({'rowStart': 0} if backend() == 'native' else {}),
            queryFreeSurfaceMask=freeSurfaceMask, referenceFreeSurfaceMask=referenceFreeSurfaceMask,
            queryNormals=normals, referenceNormals=referenceNormals,
        )
