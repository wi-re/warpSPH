"""mDBC no-penetration velocity shift.

Computes a per-fluid-particle corrective velocity shift that discourages
penetration through nearby mDBC boundary/ghost surfaces: for each fluid-ghost
pair within a distance/normal-offset threshold and closing on the boundary
(three per-axis conditions on distance, normal offset, and sign of the
relative-velocity/normal dot product), it accumulates a `-factor * dv * norm
* norm` correction term along the ghost's outward normal and averages it over
qualifying neighbor directions. `computeMdbcNoPenShift` is the public
entry point (`BoundaryToFluid` direction); it returns zeros when there are no
boundary particles.

The first ~185 lines of this file are dead, commented-out code from an
earlier `mDBCPenetrationCheck` implementation and are not executed; the live
code begins at `computeMdbcNoPenShift_Func_i` below (separate, already-tracked
cleanup item -- see docs/historic_plans/CLEANUP_PLAN.md -- to remove them).
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore.autograd import RowRole
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...utils.syncFree import deviceConstant
from ._util import stateHasBoundaryParticles

__all__ = ['computeMdbcNoPenShift']

if BACKEND == "warp":
    from ._warp_nopenshift import _MDBC_NOPEN_SHIFT
else:
    from .native.nt_mdbc import declaration
    _MDBC_NOPEN_SHIFT = declaration((
        ExtraSpec("queryVelocities", ExtraKind.TENSOR),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR),
        ExtraSpec("queryOffsets", ExtraKind.TENSOR),
        ExtraSpec("referenceOffsets", ExtraKind.TENSOR),
        ExtraSpec("spacing", ExtraKind.TENSOR, RowRole.REPLICATED),
    ))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_nopenshift
    return getattr(_warp_nopenshift, name)


def computeMdbcNoPenShiftWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    
    queryVelocities : Optional[torch.Tensor] = None, referenceVelocities: Optional[torch.Tensor] = None,
    queryOffsets: Optional[torch.Tensor] = None, referenceOffsets: Optional[torch.Tensor] = None,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    *, spacing,
):
    spacing = spacing.reshape(1) if isinstance(spacing, torch.Tensor) else deviceConstant(
        [spacing], queryParticles.positions.dtype, queryParticles.positions.device)
    if referenceVelocities is None:
        referenceVelocities = queryVelocities
    if referenceOffsets is None:
        referenceOffsets = queryOffsets
    with record_function("warpSPH[computeMdbcNoPenShift]"):
        with record_function("warpSPH[computeMdbcNoPenShift] - Preprocessing"):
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

        with record_function("warpSPH[computeMdbcNoPenShift] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _MDBC_NOPEN_SHIFT
            if backend() == 'native':
                from .native.nt_mdbc import native_spec
                selected = native_spec(selected)
            return launchOperator(
                selected, ctx,
                queryVelocities=queryVelocities, referenceVelocities=referenceVelocities,
                queryOffsets=queryOffsets, referenceOffsets=referenceOffsets, spacing=spacing,
            )


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeMdbcNoPenShift_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )


def computeMdbcNoPenShift(currentState: Any, config: Any, schemeConfig: Any, adjacency: Optional[Union[AdjacencyList, CompactHashMap]]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not stateHasBoundaryParticles(currentState, config):
        # No boundary particles, return zero shift
        return torch.zeros_like(currentState.velocities)
    with record_function("warpSPH - (mdbc) - computeMdbcNoPenShift"):
        nopenshift = computeMdbcNoPenShiftWarp(
            currentState,
            operationProperties = OperationProperties(
                kernel = config.kernel,
                operation = WarpOperation.Interpolate,
                supportMode = SupportScheme.Gather,
                operationMode = OperationDirection.BoundaryToFluid,
            ),
            domain = config.domain,
            spacing = config.dx,
            adjacency = adjacency,
            queryOffsets = currentState.ghostOffsets,
            queryVelocities = currentState.velocities
        )
        return nopenshift[0]
