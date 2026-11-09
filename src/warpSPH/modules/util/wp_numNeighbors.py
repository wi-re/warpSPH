"""Per-particle neighbor count: `countNeighborsWarp` counts, for each query
particle, the number of reference particles with a nonzero kernel value
(i.e. within kernel support) under the given `OperationProperties`/
correction terms; `countNeighbors` is a convenience wrapper that builds
those properties (`SupportScheme.SuperSymmetric`, all-to-all, naive
gradient mode) from a `SimulationConfig`. The neighbor loop reuses the
generic `WarpOperation.Gradient` kernel-launch plumbing even though no
gradient is actually computed.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function

__all__ = ['countNeighborsWarp', 'countNeighbors']

if BACKEND == "warp":
    from ._warp_numNeighbors import _COUNT_NEIGHBORS
else:
    from .native.nt_util import declaration
    _COUNT_NEIGHBORS = declaration(0, ())


def countNeighborsWarp(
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
    with record_function("warpSPH[countNeighbors]"):
        with record_function("warpSPH[countNeighbors] - Preprocessing"):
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

        with record_function("warpSPH[countNeighbors] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _COUNT_NEIGHBORS
            if backend() == 'native':
                from .native.nt_util import native_spec
                selected = native_spec(selected, 0)
            return launchOperator(selected, ctx)


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, countNeighbors_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result


from ...configurations.simulationConfig import SimulationConfig
def countNeighbors(
    queryState: Any,
    config : SimulationConfig, schemeConfig: Any,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None,
):
    return countNeighborsWarp(
        queryParticles = queryState,
        operationProperties = OperationProperties(
            kernel = config.kernel,
            operation = WarpOperation.Gradient,
            supportMode = SupportScheme.SuperSymmetric,
            operationMode = OperationDirection.AllToAll,
            gradientMode = GradientScheme.Naive
        ),
        domain = config.domain,
        adjacency = adjacency
    )