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


