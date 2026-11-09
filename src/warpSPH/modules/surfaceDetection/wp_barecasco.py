"""Warp kernel implementation of Barecasco-style surface detection. A first
neighbor pass accumulates a per-particle "cover vector" (sum of unit
`x_ij / (r_ij + 1e-14 * h_i)` directions over kernel-supported neighbors,
the epsilon avoiding a zero-distance divide); a second pass then counts, per
particle, how many neighbors have their direction within
`barecascoThreshold / 2` of the (normalized) cover vector, or fall back to
counting all neighbors when the cover vector's magnitude is `<= 0.5`. The
caller (`barecascoDetection.py`) thresholds this count (`< 0.5`) to get a
surface flag, and uses the normalized cover vector as the surface normal.
Aliased query/reference position tensors use an identity-aware direction
adjoint for finite self pairs. This removes cancelling 1e14-sized partials
without changing the primal direction. Nonfinite directions/seeds retain
historical replay behavior.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['computeBarecascoSurfaceDetectionWarp']

if BACKEND == "warp":
    from ._warp_barecasco import _BARECASCO_SURFACE_DETECTION
    from warp import int32 as _hostInt, bool as _hostBool
else:
    scalar_t = float
    _hostInt, _hostBool = int, bool
    from .native.nt_surface import declaration
    _BARECASCO_SURFACE_DETECTION = declaration(3, (ExtraSpec("samePositions", ExtraKind.SCALAR), ExtraSpec("barecascoThreshold", ExtraKind.SCALAR)))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_barecasco
    return getattr(_warp_barecasco, name)


def computeBarecascoSurfaceDetectionWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    barecascoThreshold: float = 1.5, # type: ignore

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("warpSPH[computeBarecascoSurfaceDetection]"):
        with record_function("warpSPH[computeBarecascoSurfaceDetection] - Preprocessing"):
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

        with record_function("warpSPH[computeBarecascoSurfaceDetection] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _BARECASCO_SURFACE_DETECTION
            if backend() == 'native':
                from .native.nt_surface import native_spec
                selected = native_spec(selected, 3)
            return launchOperator(
                selected, ctx, **({'rowStart': 0} if backend() == 'native' else {}),
                samePositions=queryParticles.positions is referenceParticles.positions,
                barecascoThreshold=scalar_t(barecascoThreshold),
            )


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeBarecascoSurfaceDetection_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    # return warp_result

