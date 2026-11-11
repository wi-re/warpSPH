"""Warp kernel for Michel et al. 2022 (`literature/michel2022`) Eq. (20)'s
characteristic velocity `U_char_i = U_lim_i = max_j |(u_j - u_i) . x_hat_ij|`,
the relative (hence Galilean- and local-rotation-invariant, PST_ALE_PLAN.md
Part 2.1) velocity scale that replaces the Mach-number-based `U_char` of
`sample.wp_deltaShift`'s delta-SPH law in `modules.shifting.michel`'s Eq. (22).

Split into a forward-only argmax pass (`computeUChar_Func_i_argmax` /
`computeUChar_Func_Adjacency_argmax`) that finds the winning neighbor index
via a loop-carried `wp.max`-style reassignment, followed by a single
re-evaluation of the actual value for just that index
(`computeUChar_valueAt`), done outside any loop -- the same split
`modules.shockCapturing.wp_vsig` uses and for the same reason: warp-lang
1.15.0's reverse-mode AD silently zeroes the adjoint of a value produced by
loop-carried max reassignment, but is safe once only the winning *index* (an
int, never differentiated by Warp) crosses out of the loop.
`computeUCharWarp` is the torch-facing entry point. A particle with no
in-support neighbor returns `0.0`.

Native dispatch does not import reference Warp kernel declarations.
"""
from __future__ import annotations
from typing import Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function

__all__ = ['computeUCharWarp']

if BACKEND == 'warp':
    from ._warp_michelUChar import _UCHAR
else:
    from .native.nt_shift import declaration
    _UCHAR = declaration(2, (
        ExtraSpec('queryVelocities', ExtraKind.TENSOR),
        ExtraSpec('referenceVelocities', ExtraKind.TENSOR),
    ))


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    from . import _warp_michelUChar
    return getattr(_warp_michelUChar, name)


def computeUCharWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    queryVelocities: Optional[torch.Tensor] = None, referenceVelocities: Optional[torch.Tensor] = None,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    # Mirrors wp_vsig.py's computeVsigWarp fallback chain exactly: fall back
    # to queryVelocities first (so a caller that only supplies
    # queryVelocities -- the common case, a bare reference ParticleState with
    # no .velocities attribute -- doesn't hit an AttributeError), then to
    # each particle set's own .velocities attribute if it has one.
    if referenceVelocities is None:
        referenceVelocities = queryVelocities

    referenceParticles = referenceParticles if referenceParticles is not None else queryParticles
    queryVelocities_ = queryVelocities if queryVelocities is not None else (queryParticles.velocities if hasattr(queryParticles, 'velocities') else None)
    referenceVelocities_ = referenceVelocities if referenceVelocities is not None else (referenceParticles.velocities if hasattr(referenceParticles, 'velocities') else None)

    if queryVelocities_ is None:
        raise ValueError("Velocities must be provided either through queryVelocities or as a property of queryParticles.")

    with record_function("warpSPH[computeUChar]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=referenceParticles,
            corrections=Corrections(
                volumes=(queryVolumes, referenceVolumes),
                crk=crkState, gradH=gradHState, renorm=renormalizationState,
            ),
        )
        from ...native import backend
        selected=_UCHAR
        if backend()=='native':
            from .native.nt_shift import native_spec
            selected=native_spec(selected,2)
        return launchOperator(
            selected, ctx, **({'rowStart':0} if backend()=='native' else {}),
            queryVelocities=queryVelocities_, referenceVelocities=referenceVelocities_,
        )
