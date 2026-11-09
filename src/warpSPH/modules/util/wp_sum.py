"""Generic per-particle neighbor reduction: `warpSum` sums `queryValues[j]`
(any warp dtype) over every reference particle `j` within kernel support of
`i` — an unweighted sum gated by `w_ij > 0`, not a kernel-weighted average;
`sumOverNeighbors` is a convenience wrapper that builds the operation
properties (`SupportScheme.SuperSymmetric`, all-to-all, via
`WarpOperation.Divergence`) from a `SimulationConfig`.

The native route preserves the field dtype and supplies deterministic field
backward/VJP plus a classic-dual JVP and its first reverse. Admission is a
discrete predicate: geometry/correction derivatives are zero at ordinary
finite inputs. Singular zero-seeded reference replay is retained separately
from the admitted field transpose. The Warp declaration has no JVP rule and
its reverse is detached. Row-chunk execution retains its shared eager/no-AD
contract. Native packed/dtype extensions have independent equation tests where
the reference's generic zero-value bridge cannot construct that field type.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from ...enumTypes import *

__all__ = ['warpSum', 'sumOverNeighbors']

if BACKEND == "warp":
    from ._warp_sum import _WARP_SUM
else:
    from .native.nt_util import declaration
    _WARP_SUM = declaration(1, (ExtraSpec("queryValues", ExtraKind.TENSOR),))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _warp_sum
    return getattr(_warp_sum, name)


def warpSum(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,

    queryValues : torch.Tensor,

    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
):
    with record_function("warpSPH[warpSum]"):
        with record_function("warpSPH[warpSum] - Preprocessing"):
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

        with record_function("warpSPH[warpSum] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            selected = _WARP_SUM
            if backend() == 'native':
                from .native.nt_util import native_spec
                selected = native_spec(selected, 1)
            return launchOperator(selected, ctx, queryValues=queryValues)


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, warpSum_Kernel, outputSize, outputDtype,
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
def sumOverNeighbors(
    currentState: ParticleState,
    config: SimulationConfig, schemeConfig: Any,
    values: torch.Tensor,
    adjacency: Optional[Union[AdjacencyList, CompactHashMap]],
):
    return warpSum(
        queryParticles = currentState,
        operationProperties = OperationProperties(
            kernel = config.kernel,
            operation = WarpOperation.Divergence,
            supportMode = SupportScheme.SuperSymmetric,
            operationMode = OperationDirection.AllToAll,
        ),
        domain = config.domain,

        queryValues = values,

        adjacency = adjacency
    )