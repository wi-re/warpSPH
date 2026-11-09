"""Warp kernel implementation of one dilation pass over a free-surface mask:
for each particle, sums `freeSurfaceMask[j]` over kernel-supported neighbors
(`w_ij > 0`), no gradient/renormalization terms applied despite the
correction-data plumbing being threaded through. `dilateSurfaceMaskWarp` is
the torch-facing wrapper called (usually repeatedly) by `dilation.py`.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['dilateSurfaceMaskWarp']

if BACKEND == "warp":
    from ._warp_dilate import _DILATE_SURFACE_MASK
    from warp import int32 as _hostInt, bool as _hostBool
else:
    scalar_t = float
    _hostInt, _hostBool = int, bool
    from .native.nt_surface import declaration
    _DILATE_SURFACE_MASK = declaration(2, (ExtraSpec("freeSurfaceMask", ExtraKind.TENSOR),))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_dilate
    return getattr(_warp_dilate, name)


def dilateSurfaceMaskWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    freeSurfaceMask : torch.Tensor,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("warpSPH[dilateSurfaceMask]"):
        with record_function("warpSPH[dilateSurfaceMask] - Preprocessing"):
            # Preprocessing and input validation
            device = queryParticles.positions.device
            # args, device, dim = parseArguments(
            #     queryParticles, operationProperties, domain,
            #     queryVolumes, referenceVolumes,
            #     adjacency,
            #     referenceParticles,
            #     crkState,
            #     gradHState,
            #     renormalizationState,
            # )

            referenceParticles = referenceParticles if referenceParticles is not None else queryParticles

        with record_function("warpSPH[dilateSurfaceMask] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _DILATE_SURFACE_MASK
            if backend() == 'native':
                from .native.nt_surface import native_spec
                selected = native_spec(selected, 2)
            return launchOperator(selected, ctx, **({'rowStart': 0} if backend() == 'native' else {}), freeSurfaceMask=freeSurfaceMask)


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, dilateSurfaceMask_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result
