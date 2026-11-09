"""Warp kernel computing the grad-h correction term omega_i = 1 - sum_j (dh/drho) m_j (dW/dh)_ij.

``computeOmegaWarp`` is the torch-facing entry point, used both as the
Newton-iteration derivative in ``optimalSupportMonaghan`` and as the grad-h
correction factor consumed directly by the compSPH/monaghan schemes
(re-exported package-wide as ``computeOmega``).

The native runtime loads its own declaration without importing reference kernels.
"""
from __future__ import annotations

from typing import Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function

__all__ = ['computeOmegaWarp']

if BACKEND == "warp":
    from ._warp_omega import _OMEGA
else:
    from .native.nt_support import declaration
    _OMEGA = declaration(0)

def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_omega
    return getattr(_warp_omega, name)


def computeOmegaWarp(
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
    with record_function("warpSPH[computeOmega]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=referenceParticles,
            corrections=Corrections(
                volumes=(queryVolumes, referenceVolumes),
                crk=crkState, gradH=gradHState, renorm=renormalizationState,
            ),
        )
        from ...native import backend
        selected=_OMEGA
        if backend()=='native':
            from .native.nt_support import native_spec
            selected=native_spec(selected,0)
        return launchOperator(selected, ctx)


        # with record_function("warpSPH[CRKVolume] - Preprocessing"):
        #     # Preprocessing and input validation
        #     args, device, dim = parseArguments(
        #         queryParticles, operationProperties, domain,
        #         queryVolumes, referenceVolumes,
        #         adjacency,
        #         referenceParticles,
        #         crkState,
        #         gradHState,
        #         renormalizationState,
        #     )

        #     outputSize = queryParticles.positions.shape[0]
        #     outputDtype = castTorchToWarpAsBuiltins(queryParticles.densities).dtype

        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeOmega_Kernel, outputSize, outputDtype,
        #         *args,
        #     )

    return warp_result
