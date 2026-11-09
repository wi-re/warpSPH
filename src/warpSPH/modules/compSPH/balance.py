"""compSPH pairwise energy-partition factor.

Computes `f_ij`, the fraction of pair-wise thermal work assigned to particle
`i` (vs. `j`) for each interacting pair, consuming the pressure/viscosity
accelerations produced by `accel.py`. Selectable via `EnergyScheme`:
`equalWork` (fixed 0.5), `PdV` (pressure-work weighted, noted in-code as not
working with the current multistep code), `diminishing`, `monotonic`,
`hybrid` (blend of the two), and `CRK` (entropy-ratio based, per CRKSPH).
Several branches use small epsilons (`1.0e-14`) to guard divisions.
"""
from __future__ import annotations
from typing import Any, Optional, Union, Tuple
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from warpSPHCore.profiling import record_function
from warpSPHCore.autograd.scalar_arg import asScalarArg
from ..eos.materials import uniformMaterialTable
from ...enumTypes import EnergyScheme
from ...utils.syncFree import deviceConstant

__all__ = ['computeCompSPHBalanceTermWarp']
if BACKEND == 'warp':
    from ._warp_balance import _COMPSPH_BALANCE_TERM
else:
    from .native.nt_balance import declaration
    _COMPSPH_BALANCE_TERM = declaration((
        ExtraSpec("queryVelocities", ExtraKind.TENSOR),
        ExtraSpec("referenceVelocities", ExtraKind.TENSOR),
        ExtraSpec("queryEnergies", ExtraKind.TENSOR),
        ExtraSpec("referenceEnergies", ExtraKind.TENSOR),
        ExtraSpec("queryPressures", ExtraKind.TENSOR),
        ExtraSpec("referencePressures", ExtraKind.TENSOR),
        ExtraSpec("pairWisePressureAccel", ExtraKind.TENSOR),
        ExtraSpec("pairWiseViscosityAccel", ExtraKind.TENSOR),
        ExtraSpec("energyScheme", ExtraKind.SCALAR),
        ExtraSpec("dt", ExtraKind.TENSOR),
        ExtraSpec("gamma", ExtraKind.TENSOR),
        ExtraSpec("materialTable", ExtraKind.SCALAR),
        ExtraSpec("queryMaterials", ExtraKind.TENSOR),
        ExtraSpec("referenceMaterials", ExtraKind.TENSOR),
    ))


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    from . import _warp_balance
    return getattr(_warp_balance, name)


def computeCompSPHBalanceTermWarp(
    queryParticles: ParticleState,
    operationProperties: OperationProperties,
    domain: DomainDescription,
    
    energyScheme: EnergyScheme,
    dt: Union[float, torch.Tensor],
    gamma: Union[float, torch.Tensor],

    pairWise_pressureAccel: torch.Tensor, #ap_ij
    pairWise_viscosityAccel: torch.Tensor, #av_ij

    queryEnergies: Optional[torch.Tensor] = None, referenceEnergies: Optional[torch.Tensor] = None,
    queryVelocities : Optional[torch.Tensor] = None, referenceVelocities: Optional[torch.Tensor] = None,
    queryPressures: Optional[torch.Tensor] = None, referencePressures: Optional[torch.Tensor] = None,
    queryVolumes: Optional[torch.Tensor] = None, referenceVolumes: Optional[torch.Tensor] = None,

    adjacency: Optional[Union[AdjacencyList, CompactHashMap]] = None, # if none a datastructure is created for EVERY operation!,
    referenceParticles: Optional[ParticleState] = None,
    crkState: Optional[CRKState] = None,
    gradHState: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], GradHState]] = None,
    renormalizationState: Optional[Union[torch.Tensor,RenormalizationState]] = None,
    materialTable=None,
    materialGammas=None,
):
    if adjacency is None or isinstance(adjacency, CompactHashMap):
        raise ValueError("This module requires an adjacency structure.")
    if referenceVelocities is None:
        referenceVelocities = queryVelocities
    if referenceEnergies is None:
        referenceEnergies = queryEnergies
    if referencePressures is None:
        referencePressures = queryPressures
    with record_function("warpSPH[computeCompSPHBalanceTerm]"):
        with record_function("warpSPH[computeCompSPHBalanceTerm] - Preprocessing"):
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
            
            queryEnergies_ = queryEnergies if queryEnergies is not None else (queryParticles.internalEnergies if hasattr(queryParticles, 'internalEnergies') else None)
            queryVelocities_ = queryVelocities if queryVelocities is not None else (queryParticles.velocities if hasattr(queryParticles, 'velocities') else None)
            queryPressures_ = queryPressures if queryPressures is not None else (queryParticles.pressures if hasattr(queryParticles, 'pressures') else None)

            referenceEnergies_ = referenceEnergies if referenceEnergies is not None else (referenceParticles.internalEnergies if hasattr(referenceParticles, 'internalEnergies') else None)
            referenceVelocities_ = referenceVelocities if referenceVelocities is not None else (referenceParticles.velocities if hasattr(referenceParticles, 'velocities') else None)
            referencePressures_ = referencePressures if referencePressures is not None else (referenceParticles.pressures if hasattr(referenceParticles, 'pressures') else None)


            if queryVelocities_ is None:
                raise ValueError("Velocities must be provided either through queryVelocities or as a property of queryParticles.")
            if queryEnergies_ is None:
                raise ValueError("Energies must be provided either through queryEnergies or as a property of queryParticles.")
            if queryPressures_ is None:
                raise ValueError("Pressures must be provided either through queryPressures or as a property of queryParticles.")
            
            # print(f'Energy Scheme: {energyScheme} [value: {energyScheme.value}]')

        with record_function("warpSPH[computeCompSPHBalanceTerm] - Kernel Execution"):
            ctx = SPHContext(
                query=queryParticles, properties=operationProperties, domain=domain,
                adjacency=adjacency, reference=referenceParticles,
                corrections=Corrections(
                    volumes=(queryVolumes, referenceVolumes),
                    crk=crkState, gradH=gradHState, renorm=renormalizationState,
                ),
            )
            from ...native import backend
            native = backend() == 'native'
            if not native:
                from warp import int32 as warpEnergyCode
            selected = _COMPSPH_BALANCE_TERM
            if native:
                from .native.nt_balance import balance_spec
                if materialTable is not None and materialGammas is None:
                    raise NotImplementedError('Native material partitions require the Torch materialGammas table')
                selected = balance_spec(selected)
            table = ((materialGammas if materialGammas is not None else queryParticles.positions.new_empty(0)) if native
                     else (materialTable if materialTable is not None else uniformMaterialTable(device)))
            return launchOperator(
                selected, ctx,
                queryVelocities=queryVelocities_, referenceVelocities=referenceVelocities_,
                queryEnergies=queryEnergies_, referenceEnergies=referenceEnergies_,
                queryPressures=queryPressures_, referencePressures=referencePressures_,
                pairWisePressureAccel=pairWise_pressureAccel, pairWiseViscosityAccel=pairWise_viscosityAccel,
                energyScheme=(int(energyScheme.value) if native else warpEnergyCode(energyScheme.value)), dt=asScalarArg(dt, device=device),
                materialTable=table,
                queryMaterials=queryParticles.materials if materialTable is not None else queryParticles.kinds,
                referenceMaterials=referenceParticles.materials if materialTable is not None else referenceParticles.kinds,
                gamma=asScalarArg(gamma if isinstance(gamma, torch.Tensor) else deviceConstant([float(gamma)], get_torch_precision(), device), device=device),
            )


        # with record_function("warpSPH[CRKVolume] - Kernel Execution"):
        #     warp_result = warpWrapper(
        #         launch_kernel, computeCompSPHBalanceTerm_Kernel, outputSize, outputDtype,
        #         *args,
        #         queryVelocities_, referenceVelocities_,
        #         queryEnergies_, referenceEnergies_,
        #         individual_cs, queryCs_, referenceCs_,
        #         viscositySwitch, queryAlphas_, referenceAlphas_,
        #         explicitPressure, queryPressures_, referencePressures_,
        #         conductivityParams
        #     )

    return warp_result
