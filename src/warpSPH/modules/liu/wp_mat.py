"""Warp kernels assembling the moving-least-squares moment system used by the
`liu` interpolation routines.

For each query point, accumulates a `(dim+1)`-vector `[<q>, <grad q>]` and the
corresponding `(dim+1) x (dim+1)` moment matrix (kernel-weighted 0th/1st-order
terms: `[1, x]` interpolation and covariance blocks) over its neighbors, plus
a Shepard normalization sum and a raw neighbor count (particles within one
support radius). `computeLiuMatricesWarp` is the public entry point;
`interpolateLiuLiu` in `interp.py` inverts the resulting matrix to solve for
the local linear fit.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function

__all__ = ['computeLiuMatricesWarp']

if BACKEND == "warp":
    from ._warp_mat import _LIU_MATRICES
else:
    from .native.nt_liu import declaration
    _LIU_MATRICES = declaration((
        ExtraSpec("queryPositions", ExtraKind.TENSOR),
        ExtraSpec("referenceQuantities", ExtraKind.TENSOR),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_mat
    return getattr(_warp_mat, name)


def computeLiuMatricesWarp(
    queryPositions: torch.Tensor,
    referenceParticles: ParticleState,
    referenceQuantities: torch.Tensor,
    operationProperties: OperationProperties,
    domain: DomainDescription,


    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("warpSPH[computeLiuMatrices]"):
        with record_function("warpSPH[computeLiuMatrices] - Preprocessing"):
            # Preprocessing and input validation
            device = referenceParticles.positions.device
            # args, device, dim = parseArguments(
            #     queryParticles, operationProperties, domain,
            #     queryVolumes, referenceVolumes,
            #     adjacency,
            #     referenceParticles,
            #     crkState,
            #     gradHState,
            #     renormalizationState,
            # )

        with record_function("warpSPH[computeLiuMatrices] - Kernel Execution"):
            ctx = SPHContext(
                query=referenceParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _LIU_MATRICES
            if backend() == 'native':
                from .native.nt_liu import native_spec
                selected = native_spec(selected)
            return launchOperator(
                selected, ctx,
                queryPositions=queryPositions,
                referenceQuantities=referenceQuantities,
            )


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeLiuMatrices_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result
