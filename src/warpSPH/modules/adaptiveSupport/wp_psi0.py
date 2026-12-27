"""Warp kernel computing the per-particle Owen psi_0/psi_0_H statistics (kernel-value and kernel-gradient sums, h-rescaled and dim-th-rooted) used to drive the Owen adaptive-support lookup table.

``computePsi0Warp`` is the torch-facing entry point; ``psi_0`` is the
``1/dim``-th root of the accumulated (h-rescaled) kernel-value sum and
``psi_0_H`` the same for the kernel-gradient-norm sum, matching the
quantities the Owen lookup table (``owenLUT.py``) was built against.

The native runtime loads its own declaration without importing reference kernels.
"""
from __future__ import annotations

from typing import Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function

__all__ = ['computePsi0Warp']

if BACKEND == "warp":
    from ._warp_psi0 import _PSI0, _PSI_H
else:
    from .native.nt_support import declaration
    _PSI0 = declaration(1)

def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_psi0
    return getattr(_warp_psi0, name)


def _computePsiHWarp(queryParticles, operationProperties, domain, adjacency):
    # The eager Owen solve only consumes the gradient moment of its flat CSR.
    context = SPHContext(query=queryParticles, properties=operationProperties,
                         domain=domain, adjacency=adjacency)
    return launchOperator(_PSI_H, context)


def computePsi0Warp(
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
    with record_function("warpSPH[computePsi0]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=referenceParticles,
            corrections=Corrections(
                volumes=(queryVolumes, referenceVolumes),
                crk=crkState, gradH=gradHState, renorm=renormalizationState,
            ),
        )
        from ...native import backend
        selected=_PSI0
        if backend()=='native':
            from .native.nt_support import native_spec
            selected=native_spec(selected,1)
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
        #         launch_kernel, computePsi0_Kernel, outputSize, outputDtype,
        #         *args,
        #     )

    return warp_result
