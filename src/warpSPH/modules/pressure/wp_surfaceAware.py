"""Pressure-force operator supporting several pressure-symmetrization
formulations selected via `enumTypes.PressureForceScheme`
(`conservative`, `nonConservative`, an Antuono-style surface-aware blend,
one-sided `i`/`j`, and `symmetric`). The Antuono formulation is the Tensile
Instability Control switch of Sun, Colagrossi, Marrone, Antuono & Zhang,
*Multi-resolution Delta-plus-SPH with tensile instability control*, Comput.
Phys. Commun. 224:63-80 (2018) (`sun2018`), Eq. (9): it switches to the
symmetric form when the *query* particle's own pressure is non-negative, or
the query particle is flagged as a free-surface particle (`querySurfaceMask`),
and falls back to the antisymmetric ("conservative") form only when the query
particle is both in tension and away from the free surface. The condition is
on the query particle alone -- the reference particle's pressure does not
participate in the switch, per the equation. Output is the negated
pressure-gradient term divided by density.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import PressureForceScheme

if BACKEND == "warp":
    from ._warp_surfaceAware import _PRESSURE_SURFACE_AWARE
    from warp import int32 as _hostInt
else:
    _hostInt = int
    from ..deltaSPH.native.nt_diffusion import declaration
    _PRESSURE_SURFACE_AWARE = declaration(2, (
        ExtraSpec("queryPressures", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["queryPressures"].shape[0] == 1 else RowRole.QUERY),
        ExtraSpec("referencePressures", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["referencePressures"].shape[0] == 1 else RowRole.REFERENCE),
        ExtraSpec("querySurfaceMask", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["querySurfaceMask"].shape[0] == 1 else RowRole.QUERY),
        ExtraSpec("referenceSurfaceMask", ExtraKind.TENSOR, lambda ctx, extras: RowRole.REPLICATED if extras["referenceSurfaceMask"].shape[0] == 1 else RowRole.REFERENCE),
        ExtraSpec("queryMaskIsField", ExtraKind.SCALAR),
        ExtraSpec("pressureTerm", ExtraKind.SCALAR),
        ExtraSpec("cubicTensile", ExtraKind.SCALAR),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_surfaceAware
    return getattr(_warp_surfaceAware, name)


def computePressureSurfaceAwareWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    
    pressureTerm: PressureForceScheme = PressureForceScheme.conservative,
    queryPressures: Optional[torch.Tensor] = None, referencePressures: Optional[torch.Tensor] = None,
    querySurfaceMask: Optional[torch.Tensor] = None, referenceSurfaceMask: Optional[torch.Tensor] = None,
    
    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    *, cubicTensile: bool = False,
):
    if cubicTensile and (operationProperties.kernel != KernelFunctions.CubicSpline
                         or pressureTerm != PressureForceScheme.nonConservative):
        raise ValueError("Stock cubic tensile pressure requires a cubic spline and the summed pressure form")
    if referencePressures is None:
        referencePressures = queryPressures
    if referenceSurfaceMask is None:
        referenceSurfaceMask = querySurfaceMask
    with record_function("warpSPH[computePressureSurfaceAware]"):
        with record_function("warpSPH[computePressureSurfaceAware] - Preprocessing"):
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
            querySurfaceMask_ = querySurfaceMask if querySurfaceMask is not None else getCachedDummyTensor((1,), dtype=torch.int32, device=device)
            referenceSurfaceMask_ = referenceSurfaceMask if referenceSurfaceMask is not None else getCachedDummyTensor((1,), dtype=torch.int32, device=device)

        with record_function("warpSPH[computePressureSurfaceAware] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _PRESSURE_SURFACE_AWARE
            if backend() == 'native':
                if cubicTensile:
                    raise NotImplementedError("Stock cubic tensile pressure requires Warp")
                from ..deltaSPH.native.nt_diffusion import native_spec
                selected = native_spec(selected, 2)
            return launchOperator(
                selected, ctx,
                queryPressures=queryPressures, referencePressures=referencePressures,
                querySurfaceMask=querySurfaceMask_, referenceSurfaceMask=referenceSurfaceMask_,
                queryMaskIsField=_hostInt(querySurfaceMask_.shape[0] > 1),
                pressureTerm=_hostInt(pressureTerm.value), cubicTensile=cubicTensile,
            )

        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computePressureSurfaceAware_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         viscosityParams
        #     )

    return warp_result
