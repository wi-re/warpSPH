"""Native CompSPH force/work recomputation without expanded pair arrays.

The shared pair function preserves mean-gradient force and gather heating.
Partition only after the completed stage acceleration/enforced updates exist.
Walls/materials/AD and alternative partitions use the expanded reference route.
"""
from typing import Any
import torch
import warp as wp
from warp.types import vector
from warpSPHCore import *
from ..compSPH.chunkedWork import workBuffer,workInputs
from ..dissipation import DiffusionParameters
from ..crk.partition import crkEntropyFraction
from ..crk.storage import derivativeInputs
from ...enumTypes import EnergyScheme
from .accel import computeCompSPHPair,_COMPSPH_ACCEL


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


@wp.kernel
def _compWorkKernel(
    queryState:Any,referenceState:Any,domainState:domainData,
    useAdjacency:wp.bool,adjacencyState:adjacencyData,gridState:gridData,correctionData:Any,
    kernelProperties:kernelState,
    queryVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),referenceVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    queryEnergies:wp.array(dtype=scalar_t),referenceEnergies:wp.array(dtype=scalar_t),
    individualCs:wp.bool,queryCs:wp.array(dtype=scalar_t),referenceCs:wp.array(dtype=scalar_t),
    viscositySwitch:wp.bool,queryAlphas:wp.array(dtype=scalar_t),referenceAlphas:wp.array(dtype=scalar_t),
    explicitPressure:wp.bool,queryPressures:wp.array(dtype=scalar_t),referencePressures:wp.array(dtype=scalar_t),
    viscosityParams:DiffusionParameters,calculateDudt:wp.bool,retainPairs:wp.bool,
    half:wp.array(dtype=vector(length=Any,dtype=scalar_t)),finalHalf:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    dt:wp.array(dtype=scalar_t),gamma:scalar_t,weight:scalar_t,add:wp.bool,reduce:wp.bool,
    work:wp.array(dtype=vector(length=Any,dtype=scalar_t)),rowStart:wp.int32,rate:wp.array(dtype=scalar_t),
):
    i=wp.tid()
    xi,hi,mi,rhoi,ki=getParticle(queryState,i)
    useL,Li=getL_i(correctionData,i)
    useH,omega=getGradH_i(correctionData,i)
    useVolume,Vi=getVolume_i(correctionData,i)
    useCRK,Ai,Bi,gradAi,gradBi=getCRK_i(correctionData,i)
    csi=access_optional(queryCs,i,individualCs,viscosityParams.c_s)
    alphai=access_optional(queryAlphas,i,viscositySwitch,scalar_t(1.0))
    Pi=queryPressures[i]
    energy=scalar_t(0.0)
    begin=adjacencyState.neighborOffsets[i]
    for k in range(adjacencyState.numNeighbors[i]):
        at=begin+offset_t(k)
        j=wp.int32(adjacencyState.neighborList[at])
        ap,av,heating=computeCompSPHPair(i,j,domainState.dim,xi,hi,mi,rhoi,referenceState,domainState,kernelProperties,
            useL,Li,useH,omega,correctionData.referenceOmegas,useVolume,Vi,correctionData.referenceVolumes,
            useCRK,Ai,Bi,gradAi,gradBi,queryVelocities[i],referenceVelocities,queryEnergies[i],referenceEnergies,
            individualCs,csi,referenceCs,viscositySwitch,alphai,referenceAlphas,
            explicitPressure,Pi,referencePressures,viscosityParams,False)
        xj,hj,mj,rhoj,kj=getParticle(referenceState,j)
        pair=ap+av
        estimated=mi*wp.dot(half[j]-half[i+rowStart],pair)*dt[0]
        fraction=crkEntropyFraction(Pi,rhoi,gamma,referencePressures[j],rhoj,gamma,estimated)
        weighted=weight*(fraction*pair)
        if reduce:
            dot=scalar_t(0.0)
            for axis in range(domainState.dim):dot+=(finalHalf[j][axis]-finalHalf[i+rowStart][axis])*weighted[axis]
            energy+=dot
        elif add:work[at]=work[at]+weighted
        else:work[at]=weighted
    rate[i]=energy


_SPEC=OperatorSpec(rowChunked=True,kernel=_compWorkKernel,outputs=(OutputSpec(dtype=scalar_t,shape=ShapeOf.QUERY),),extras=_COMPSPH_ACCEL.extras+(
    ExtraSpec('half',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('finalHalf',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('dt',ExtraKind.TENSOR,RowRole.REPLICATED),
    ExtraSpec('gamma',ExtraKind.SCALAR),ExtraSpec('weight',ExtraKind.SCALAR),ExtraSpec('add',ExtraKind.SCALAR),
    ExtraSpec('reduce',ExtraKind.SCALAR),ExtraSpec('work',ExtraKind.CHUNK_TENSOR,lambda ctx,e: RowRole.REPLICATED if e['reduce'] else RowRole.CHUNK),
    ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START)))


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
