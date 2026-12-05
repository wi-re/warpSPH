"""Warp kernel computing the raw (unscaled) delta-SPH particle-shifting term:
`sum_j weight_ij * [1 + R*(w_ij/W_0)^n] * gradW_ij` (Lind et al./Sun et
al.-style anti-clustering correction), evaluated per-particle over an
adjacency list or a compact hash grid. `weight_ij` is
`0.5*m_j/(rho_i+rho_j)` (Sun's mean-density weight, the historical default,
`volumeWeighted=False`) or the plain apparent volume `V_j` (Michel 2022 Eq.
2-3's weighting, `volumeWeighted=True`) -- these are different formulas, not
just a naming difference; pass `R=0.2` to match Eq. 3 exactly when using the
latter. `computeDeltaShiftWarp` is the Python entry point;
`modules.shifting.delta.computeDeltaShift` (which re-exports it) applies the
actual `-CFL * Ma * 2 * h^2` position-delta scaling externally -- by design
this kernel does not apply it. Sun 2017 uses `dx` for the reference kernel
value. The other policies derive reference spacing from the particle volume.
Also used directly by
`sample.optimal.sampleOptimal` to relax a lattice into a glass-like layout,
and by `modules.shifting.michel` for the Michel 2022 PST's `grad-tilde(C)`.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
__all__ = ['computeDeltaShiftWarp']

if BACKEND == "warp":
    from ._warp_deltaShift import _DELTA_SHIFT
else:
    from ..modules.shifting.native.nt_shift import declaration
    _DELTA_SHIFT = declaration(1, (
        ExtraSpec("R", ExtraKind.SCALAR),
        ExtraSpec("n", ExtraKind.SCALAR),
        ExtraSpec("CFL", ExtraKind.SCALAR),
        ExtraSpec("computeMach", ExtraKind.SCALAR),
        ExtraSpec("c_max", ExtraKind.SCALAR),
        ExtraSpec("rho0", ExtraKind.SCALAR),
        ExtraSpec("dx", ExtraKind.SCALAR),
        ExtraSpec("volumeWeighted", ExtraKind.SCALAR),
    ))


def computeDeltaShiftWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    CFL: float, computeMach: bool, c_max: float,
    rho0: float, dx: float,

    R: float = 0.25, n: int = 4, volumeWeighted: bool = False,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    *, sun2017: bool = False,
):
    with record_function("warpSPH[CRKVolume]"):
        ctx = SPHContext(
            query=queryParticles, properties=operationProperties, domain=domain,
            adjacency=adjacency, reference=referenceParticles,
            corrections=Corrections(
                volumes=(queryVolumes, referenceVolumes),
                crk=crkState, gradH=gradHState, renorm=renormalizationState,
            ),
        )
        from ..native import backend
        selected=_DELTA_SHIFT
        if backend()=='native':
            if sun2017:
                raise NotImplementedError('Sun 2017 shifting requires Warp')
            from ..modules.shifting.native.nt_shift import native_spec
            selected=native_spec(selected,1)
        else:
            # Generic Warp arguments infer plain Python floats as FP32. Bind
            # physical controls directly to the selected scalar ABI instead.
            controls=(R,CFL,c_max,rho0,dx)
            if any(isinstance(value,torch.Tensor) for value in controls):
                raise TypeError('Delta-shift scalar controls must be fixed numeric configuration')
            R,CFL,c_max,rho0,dx=(scalar_t(value) for value in controls)
        return launchOperator(
            selected, ctx, **({'rowStart':0} if backend()=='native' else {}),
            R=R, n=n, CFL=CFL, computeMach=computeMach, c_max=c_max,
            rho0=rho0, dx=dx, volumeWeighted=volumeWeighted,
            **({'sun2017': sun2017} if backend() == 'warp' else {}),
        )

