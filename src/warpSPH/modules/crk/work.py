"""Direct X6 work from shared CRK pair physics, after stage acceleration is known.

Partition a fresh stage's pair acceleration using its stage-half velocity.
The first eligible flat Warp stage seeds the work buffer in the force sweep.
Other stages recompute and accumulate or directly reduce without extra pair arrays.
"""
from __future__ import annotations
from dataclasses import replace
import torch
from warpSPHCore import *
from warpSPHCore._backend import BACKEND
from ..compSPH.chunkedWork import workBuffer,workInputs
from .accel import _CRK_ACCEL
from ..eos.materials import materialRuntime,uniformMaterialTable
if BACKEND == 'warp':
    from ._warp_work import _SPEC, _CHUNK_WORK_SPEC, partitionSeededWork
else:
    scalar_t = float
    from .native.nt_accel import work_declaration
    _SPEC = work_declaration(_CRK_ACCEL.extras+(
    ExtraSpec('half',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('finalHalf',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('dt',ExtraKind.TENSOR,RowRole.REPLICATED),
    ExtraSpec('gamma',ExtraKind.SCALAR),ExtraSpec('weight',ExtraKind.SCALAR),ExtraSpec('add',ExtraKind.SCALAR),ExtraSpec('reduce',ExtraKind.SCALAR),
    ExtraSpec('work',ExtraKind.CHUNK_TENSOR,lambda ctx,e: RowRole.REPLICATED if e['reduce'] else RowRole.CHUNK),ExtraSpec('materialTable',ExtraKind.SCALAR),
    ExtraSpec('queryMaterials',ExtraKind.TENSOR,RowRole.QUERY),ExtraSpec('referenceMaterials',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START)))
    _CHUNK_WORK_SPEC = replace(_SPEC, defaultNeighborLanes=32)

def accumulateCRKWork(system,state,update,config,scheme,adjacency,stage,index,dt, *, seededWork=None):
    pw=system.pairWork
    weight=pw.weights[index]
    if weight==0:return
    reducing=pw.halfVelocity is not None
    if not reducing:
        if pw.adjacency is not None and pw.adjacency is not adjacency:
            pw.consistent,pw.work=False,None
            return
        if not pw.consistent:return
    if seededWork is not None:
        half = state.velocities + .5 * dt * update.dvdt
        timestep = torch.as_tensor(dt, device=half.device, dtype=half.dtype).reshape(1)
        partitionSeededWork(state, adjacency, half, timestep, scheme.gamma, weight, seededWork)
        pw.adjacency, pw.work = adjacency, seededWork
        return
    from ...native import backend as select_backend
    native = select_backend() == 'native'
    new=pw.work is None
    def prepare():
        work=workBuffer(pw,state,adjacency,reducing,backend='native' if native else 'warp')
        half=state.velocities+.5*dt*update.dvdt
        timestep=torch.as_tensor(dt,device=state.positions.device,dtype=state.positions.dtype).reshape(1)
        table=materialRuntime(scheme,state.densities)
        material = ((table.gammas if table is not None else state.positions.new_empty(0)) if native
                    else (table.table if table is not None else uniformMaterialTable(state.positions.device)))
        return work,half,timestep,table,material
    work,half,timestep,table,material=workInputs(adjacency,prepare)
    ctx=SPHContext(query=state,properties=OperationProperties(kernel=config.kernel,supportMode=SupportScheme.KernelMeanSymmetric),domain=config.domain,adjacency=adjacency,
        corrections=Corrections(volumes=(stage.volumes,None),crk=stage.crkState))
    spec=_CHUNK_WORK_SPEC if isinstance(adjacency,ChunkedAdjacency) else _SPEC
    if native:
        from .native.nt_accel import work_spec
        spec = work_spec(spec)
    rate=launchOperator(spec,ctx,queryVelocities=state.velocities,referenceVelocities=state.velocities,
        queryEnergies=state.internalEnergies,referenceEnergies=state.internalEnergies,individualCs=True,
        queryCs=state.soundspeeds,referenceCs=state.soundspeeds,viscositySwitch=True,queryAlphas=state.alphas,referenceAlphas=state.alphas,
        explicitPressure=True,queryPressures=state.pressures,referencePressures=state.pressures,
        conductivityParams=scheme.diffusionParams,crkViscosityParams=stage.viscosityParams,
        queryVelocityTensor=stage.velocityGradient,referenceVelocityTensor=stage.velocityGradient,
        calculateDudt=False,retainPairs=False,half=half,finalHalf=pw.halfVelocity if reducing else half,
        dt=timestep,
        gamma=scalar_t(scheme.gamma),weight=scalar_t(weight),add=not new,reduce=reducing,work=work,rowStart=0,
        materialTable=material,
        queryMaterials=state.materials if table is not None else state.kinds,
        referenceMaterials=state.materials if table is not None else state.kinds)
    if reducing:pw.deltaU=rate if pw.deltaU is None else pw.deltaU+rate
    else:pw.adjacency,pw.work=adjacency,work
