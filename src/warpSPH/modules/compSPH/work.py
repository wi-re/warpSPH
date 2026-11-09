"""Native CompSPH force/work recomputation without expanded pair arrays.

The shared pair function preserves mean-gradient force and gather heating.
Partition only after the completed stage acceleration/enforced updates exist.
Walls/materials/AD and alternative partitions use the expanded reference route.
"""
from __future__ import annotations
from typing import Any
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from ..compSPH.chunkedWork import workBuffer,workInputs
from ..crk.storage import derivativeInputs
from ...enumTypes import EnergyScheme
from .accel import _COMPSPH_ACCEL

if BACKEND == "warp":
    from ._warp_work import _SPEC
else:
    scalar_t = float
    from .native.nt_comp import declaration
    _SPEC = declaration(1, _COMPSPH_ACCEL.extras+(
    ExtraSpec('half',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('finalHalf',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('dt',ExtraKind.TENSOR,RowRole.REPLICATED),
    ExtraSpec('gamma',ExtraKind.SCALAR),ExtraSpec('weight',ExtraKind.SCALAR),ExtraSpec('add',ExtraKind.SCALAR),
    ExtraSpec('reduce',ExtraKind.SCALAR),ExtraSpec('work',ExtraKind.CHUNK_TENSOR,lambda ctx,e: RowRole.REPLICATED if e['reduce'] else RowRole.CHUNK),
    ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START)))


def useRecomputedWork(system,state,scheme,wall,index):
    return (getattr(scheme,'compPairStorage','recompute')=='recompute'
        and scheme.compatibleEnergy and scheme.energyScheme==EnergyScheme.CRK
        and wall is None and getattr(scheme,'materials',None) is None
        and getattr(scheme,'stepMode','eager') in (None,'eager')
        # Execution='graph' can be inherited without setting stepMode.
        and not getattr(scheme,'supportSolveOnGrid',False)
        and not getattr(scheme,'inPlaceAdjacency',False)
        and system.pairWork is not None and system.pairWork.weights is not None
        and index is not None and not derivativeInputs(*vars(state).values()))


def accumulateCompWork(system,state,update,config,scheme,adjacency,gradH,index,dt):
    pw=system.pairWork;weight=pw.weights[index]
    if weight==0:return
    reducing=pw.halfVelocity is not None
    if not reducing:
        if pw.adjacency is not None and pw.adjacency is not adjacency:
            pw.consistent,pw.work=False,None
            return
        if not pw.consistent:return
    new=pw.work is None
    def prepare():
        from ...native import backend
        work=workBuffer(pw,state,adjacency,reducing,backend=backend())
        half=state.velocities+.5*dt*update.dvdt
        timestep=torch.as_tensor(dt,device=state.positions.device,dtype=state.positions.dtype).reshape(1)
        return work,half,timestep
    work,half,timestep=workInputs(adjacency,prepare)
    ctx=SPHContext(query=state,properties=OperationProperties(kernel=config.kernel,supportMode=SupportScheme.KernelMeanSymmetric),domain=config.domain,adjacency=adjacency,corrections=Corrections(gradH=gradH))
    alphas=state.alphas if state.alphas is not None else state.internalEnergies
    from ...native import backend
    selected=_SPEC
    if backend()=='native':
        from .native.nt_comp import native_spec
        selected=native_spec(selected,1)
    rate=launchOperator(selected,ctx,queryVelocities=state.velocities,referenceVelocities=state.velocities,
        queryEnergies=state.internalEnergies,referenceEnergies=state.internalEnergies,
        individualCs=True,queryCs=state.soundspeeds,referenceCs=state.soundspeeds,
        viscositySwitch=state.alphas is not None,queryAlphas=alphas,referenceAlphas=alphas,
        explicitPressure=True,queryPressures=state.pressures,referencePressures=state.pressures,
        conductivityParams=scheme.diffusionParams,calculateDudt=False,retainPairs=False,
        half=half,finalHalf=pw.halfVelocity if reducing else half,
        dt=timestep,
        gamma=scalar_t(scheme.gamma),weight=scalar_t(weight),add=not new,reduce=reducing,work=work,rowStart=0)
    if reducing:pw.deltaU=rate if pw.deltaU is None else pw.deltaU+rate
    else:pw.adjacency,pw.work=adjacency,work
