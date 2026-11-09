"""Warp kernel computing the CRKSPH gradient-correction matrix M = sum_j V_j (x_ij (x) grad W_ij), V_j = m_j / rho_j.

``computeMWarp`` is the torch-facing entry point (dispatched through
``launchOperator``/``launch_kernel`` like the other ``wp_*.py`` modules); the
underlying ``@wp.func``/``@wp.kernel`` helpers accumulate the dyadic product
over each particle's neighbor list, honoring gradient renormalization, grad-h,
volume, and CRK correction flags from ``correctionData`` when enabled. The
caller (``common.computeM``) negates this kernel's raw output and typically
inverts the result (``torch.linalg.pinv``) to get the actual correction
matrix ``M_inv``, applied on the gradient index: ``V M_inv`` (OPEN_PROBLEMS §22).
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function

__all__ = ['computeMWarp']
if BACKEND == 'warp':
    from ._warp_computeM import _COMPUTE_M
else:
    from .native.nt_shock import declaration
    _COMPUTE_M = declaration(0, ())


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    from . import _warp_computeM
    return getattr(_warp_computeM, name)


def computeMWarp(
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
    with record_function("warpSPH[computeM]"):
        with record_function("warpSPH[computeM] - Preprocessing"):
            # Preprocessing and input validation
            # args, device, dim = parseArguments(
            #     queryParticles, operationProperties, domain,
            #     queryVolumes, referenceVolumes,
            #     adjacency,
            #     referenceParticles,
            #     crkState,
            #     gradHState,
            #     renormalizationState,
            # )
            device = queryParticles.positions.device

            referenceParticles = referenceParticles if referenceParticles is not None else queryParticles

        with record_function("warpSPH[computeM] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected=_COMPUTE_M
            if backend()=='native':
                from .native.nt_shock import native_spec
                selected=native_spec(selected,0)
            return launchOperator(selected,ctx,**({'rowStart':0} if backend()=='native' else {}))

        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeM_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         viscosityParams
        #     )

    return warp_result
