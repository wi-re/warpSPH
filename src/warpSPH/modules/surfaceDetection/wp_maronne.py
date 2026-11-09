"""Warp kernel implementation of the Maronne surface-detection geometry test.
For each particle, projects a trial point `T = x_i + n_i * h_i / xi` along
its normal (`xi` = `sphKernel_xi`, the kernel's characteristic support
ratio) and, per neighbor within `r_ij < h_j`, checks two conditions: (A) the
neighbor is far (`r_ij >= sqrt(2) * h_j / xi`) and inside the tube around
`T`; (B) the neighbor is near and inside a tangential band around `T`
(tangent built by a 2D perpendicular or 3D cross-product-style rotation of
`n_i`); a neighbor only counts toward A/B if the particle's normal is
non-degenerate (`|n_i| > 0.5`). `computeMaronneSurfaceDetection` (the
torch-facing wrapper) sums the per-neighbor A/B hits and thresholds the
total at `< 0.5` to produce the free-surface flag (so particles with no
qualifying neighbor, including ones with a degenerate normal, come out
flagged as surface).
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['computeMaronneSurfaceDetection']

if BACKEND == "warp":
    from ._warp_maronne import _MARONNE_SURFACE_DETECTION
    from warp import int32 as _hostInt, bool as _hostBool
else:
    scalar_t = float
    _hostInt, _hostBool = int, bool
    from .native.nt_surface import declaration
    _MARONNE_SURFACE_DETECTION = declaration(4, (ExtraSpec("surfaceNormals", ExtraKind.TENSOR),))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_maronne
    return getattr(_warp_maronne, name)


def computeMaronneSurfaceDetection(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    surfaceNormals: torch.Tensor,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("warpSPH[computeDensityDiffusion]"):
        with record_function("warpSPH[computeDensityDiffusion] - Preprocessing"):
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

        with record_function("warpSPH[computeMaronneSurfaceDetection] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _MARONNE_SURFACE_DETECTION
            if backend() == 'native':
                from .native.nt_surface import native_spec
                selected = native_spec(selected, 4)
            result = launchOperator(selected, ctx, **({'rowStart': 0} if backend() == 'native' else {}), surfaceNormals=surfaceNormals) < 0.5

            return (result).to(dtype = queryParticles.positions.dtype)


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeMaronneSurfaceDetection_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result
