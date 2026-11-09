"""Warp kernel for the Monaghan-style signal velocity v_sig = max_j(c_bar_ij - mu_ij, mu_ij <= 0) used by the viscosity switches.

Split into a forward-only argmax pass (``computeVsig_Func_i_argmax`` /
``computeVsig_Func_Adjacency_argmax``) that finds the winning neighbor index
via a loop-carried ``wp.max``-style reassignment, followed by a single
re-evaluation of the actual v_sig formula for just that index
(``computeVsig_valueAt``), done outside any loop. This two-pass split exists
because warp-lang 1.15.0's reverse-mode AD silently zeroes the adjoint of a
value produced by loop-carried max reassignment (see git history: "vsig
computation doesnt work due to the loop max function") -- the argmax pass is
safe because only the winning *index* (an int, never differentiated by Warp)
crosses out of it. ``computeVsigWarp`` is the torch-facing entry point.

Native metadata is independent of reference kernel declarations.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
from dataclasses import replace
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from warpSPHCore.radiusSearch import ChunkedAdjacency
from ...configurations.moduleConfigurations.diffusionParameters import DiffusionParameters

__all__ = ['computeVsigWarp']

if BACKEND == "warp":
    from ._warp_wp_vsig import _VSIG
else:
    from .native.nt_shock import declaration
    _VSIG = declaration(1, (
        ExtraSpec("queryVelocities", ExtraKind.TENSOR, RowRole.QUERY),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR, RowRole.REFERENCE),
        ExtraSpec("individualCs", ExtraKind.SCALAR),
        ExtraSpec("queryCs", ExtraKind.TENSOR, lambda ctx, e: RowRole.QUERY if e["individualCs"] else RowRole.REPLICATED),
        ExtraSpec("referenceCs", ExtraKind.TENSOR, lambda ctx, e: RowRole.REFERENCE if e["individualCs"] else RowRole.REPLICATED),
        ExtraSpec("rowStart", ExtraKind.SCALAR, RowRole.ROW_START),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_wp_vsig
    return getattr(_warp_wp_vsig, name)


def computeVsigWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    
    queryVelocities : Optional[torch.Tensor] = None, referenceVelocities: Optional[torch.Tensor] = None,
    queryCs: Optional[torch.Tensor] = None, referenceCs: Optional[torch.Tensor] = None,
    
    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    if referenceVelocities is None:
        referenceVelocities = queryVelocities
    if referenceCs is None:
        referenceCs = queryCs
    with record_function("warpSPH[computeVsig]"):
        with record_function("warpSPH[computeVsig] - Preprocessing"):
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
            queryVelocities_ = queryVelocities if queryVelocities is not None else (queryParticles.velocities if hasattr(queryParticles, 'velocities') else None)
            queryCs_ = queryCs if queryCs is not None else (queryParticles.soundspeeds if hasattr(queryParticles, 'soundspeeds') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))
            
            referenceVelocities_ = referenceVelocities if referenceVelocities is not None else (referenceParticles.velocities if hasattr(referenceParticles, 'velocities') else None)
            referenceCs_ = referenceCs if referenceCs is not None else (referenceParticles.soundspeeds if hasattr(referenceParticles, 'soundspeeds') else getCachedDummyTensor((1,), dtype=get_torch_precision(), device=device))
            
            if queryCs is not None or (hasattr(queryParticles, 'soundspeeds') and queryParticles.soundspeeds is not None):
                individual_cs = True
            else:            
                individual_cs = False
            
            if queryVelocities_ is None:
                raise ValueError("Velocities must be provided either through queryVelocities or as a property of queryParticles.")

        with record_function("warpSPH[computeVsig] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected=_VSIG
            if backend()=='native':
                from .native.nt_shock import native_spec
                selected=native_spec(selected,1)
            return launchOperator(
                selected,ctx,
                queryVelocities=queryVelocities_, referenceVelocities=referenceVelocities_,
                individualCs=individual_cs, queryCs=queryCs_, referenceCs=referenceCs_, rowStart=0,
            )

        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeVsig_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         viscosityParams
        #     )

    return warp_result
