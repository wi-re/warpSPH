"""Warp compatible work from fresh stage pair accelerations."""
from dataclasses import replace
import warp as wp
from typing import Any
from warp.types import vector,matrix
from warpSPHCore import *
from warpSPHCore.autograd.stream import torchWarpStream
from .accel import computeCrkSPHPair,_CRK_ACCEL
from .partition import crkEntropyFraction
from ..dissipation import DiffusionParameters
from ..eos.materials import MaterialTable


@wp.kernel(enable_backward=False)
def _partitionSeededWork(
    counts: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=offset_t),
    neighbors: wp.array(dtype=index_t),
    masses: wp.array(dtype=scalar_t),
    densities: wp.array(dtype=scalar_t),
    pressures: wp.array(dtype=scalar_t),
    half: wp.array(dtype=vector(length=Any, dtype=scalar_t)),
    dt: wp.array(dtype=scalar_t),
    gamma: scalar_t,
    weight: scalar_t,
    lanes: wp.int32,
    work: wp.array(dtype=vector(length=Any, dtype=scalar_t)),
):
    tid = wp.tid()
    i = tid // lanes
    begin = offsets[i]
    for k in range(tid % lanes, counts[i], lanes):
        edge = begin + offset_t(k)
        j = wp.int32(neighbors[edge])
        pair = work[edge]
        estimated = masses[i] * wp.dot(half[j] - half[i], pair) * dt[0]
        fraction = crkEntropyFraction(pressures[i], densities[i], gamma, pressures[j], densities[j], gamma, estimated)
        work[edge] = weight * (fraction * pair)


def partitionSeededWork(state, adjacency, half, dt, gamma, weight, work):
    """Overwrite pair acceleration with its weighted share of compatible work."""
    if adjacency.numRows == 0:
        return
    lanes = 32 if work.is_cuda else 1
    with torchWarpStream(work.device):
        wp.launch(
            _partitionSeededWork, dim=adjacency.numRows * lanes, block_dim=128, device=str(work.device),
            inputs=[
                wp.from_torch(adjacency.numNeighbors, dtype=wp.int32),
                wp.from_torch(adjacency.edgeOffsets, dtype=offset_t),
                wp.from_torch(adjacency.paddedJ, dtype=index_t),
                wp.from_torch(state.masses, dtype=scalar_t),
                wp.from_torch(state.densities, dtype=scalar_t),
                wp.from_torch(state.pressures, dtype=scalar_t),
                castTorchToWarpAsBuiltins(half), wp.from_torch(dt, dtype=scalar_t),
                scalar_t(gamma), scalar_t(weight), lanes,
            ],
            outputs=[castTorchToWarpAsBuiltins(work)],
        )


@wp.func
def _crkWorkRow(i:wp.int32,lane:wp.int32,lanes:wp.int32,
    queryState:Any,referenceState:Any,domainState:domainData,
    useAdjacency:wp.bool,adjacencyState:adjacencyData,gridState:gridData,correctionData:Any,
    kernelProperties:kernelState,
    queryVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),referenceVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    queryEnergies:wp.array(dtype=scalar_t),referenceEnergies:wp.array(dtype=scalar_t),
    individualCs:wp.bool,queryCs:wp.array(dtype=scalar_t),referenceCs:wp.array(dtype=scalar_t),
    viscositySwitch:wp.bool,queryAlphas:wp.array(dtype=scalar_t),referenceAlphas:wp.array(dtype=scalar_t),
    explicitPressure:wp.bool,queryPressures:wp.array(dtype=scalar_t),referencePressures:wp.array(dtype=scalar_t),
    viscosityParams:DiffusionParameters,crkViscosityParams:Any,
    queryVelocityTensor:wp.array(dtype=matrix(shape=(Any,Any),dtype=scalar_t)),referenceVelocityTensor:wp.array(dtype=matrix(shape=(Any,Any),dtype=scalar_t)),
    calculateDudt:wp.bool,retainPairs:wp.bool,
    half:wp.array(dtype=vector(length=Any,dtype=scalar_t)),finalHalf:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    dt:wp.array(dtype=scalar_t),gamma:scalar_t,weight:scalar_t,add:wp.bool,reduce:wp.bool,
    work:wp.array(dtype=vector(length=Any,dtype=scalar_t)),materialTable:MaterialTable,
    queryMaterials:wp.array(dtype=wp.int32),referenceMaterials:wp.array(dtype=wp.int32),
    rowStart:wp.int32,
):
    xi,hi,mi,rhoi,ki=getParticle(queryState,i)
    useL,Li=getL_i(correctionData,i)
    useVolume,Vi=getVolume_i(correctionData,i)
    useCRK,Ai,Bi,gradAi,gradBi=getCRK_i(correctionData,i)
    vi=queryVelocities[i]
    csi=access_optional(queryCs,i,individualCs,viscosityParams.c_s)
    alphai=access_optional(queryAlphas,i,viscositySwitch,scalar_t(1.0))
    Pi=queryPressures[i]
    gi=gamma
    validi=True
    if materialTable.count>0:
        im=wp.int32(queryMaterials[i])
        validi=im>=0 and im<materialTable.count
        if validi:gi=materialTable.entries[im].gamma
    energy=scalar_t(0.0)
    begin,count=laneSubRange(adjacencyState.neighborOffsets[i],adjacencyState.numNeighbors[i],lane,lanes)
    for k in range(count):
        at=begin+offset_t(k)
        j=wp.int32(adjacencyState.neighborList[at])
        ap,av,pairHeating=computeCrkSPHPair(i,j,domainState.dim,xi,hi,mi,rhoi,referenceState,correctionData,domainState,kernelProperties,
            useL,Li,Vi,Ai,Bi,gradAi,gradBi,vi,referenceVelocities,individualCs,csi,referenceCs,
            viscositySwitch,alphai,referenceAlphas,explicitPressure,Pi,referencePressures,
            viscosityParams,crkViscosityParams,queryVelocityTensor[i],referenceVelocityTensor,False)
        xj,hj,mj,rhoj,kj=getParticle(referenceState,j)
        gj=gamma
        validj=True
        if materialTable.count>0:
            jm=wp.int32(referenceMaterials[j])
            validj=jm>=0 and jm<materialTable.count
            if validj:gj=materialTable.entries[jm].gamma
        pair=ap+av
        estimated=mi*wp.dot(half[j]-half[i+rowStart],pair)*dt[0]
        fraction=crkEntropyFraction(Pi,rhoi,gi,referencePressures[j],rhoj,gj,estimated)
        if not validi or not validj:fraction=scalar_t(wp.nan)
        weighted=weight*(fraction*pair)
        if reduce:
            dot=scalar_t(0.0)
            for axis in range(domainState.dim):dot+=(finalHalf[j][axis]-finalHalf[i+rowStart][axis])*weighted[axis]
            energy+=dot
        elif add:work[at]=work[at]+weighted
        else:work[at]=weighted
    return energy


@wp.kernel
def _crkWorkKernel(
    queryState:Any,referenceState:Any,domainState:domainData,
    useAdjacency:wp.bool,adjacencyState:adjacencyData,gridState:gridData,correctionData:Any,
    kernelProperties:kernelState,
    queryVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),referenceVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    queryEnergies:wp.array(dtype=scalar_t),referenceEnergies:wp.array(dtype=scalar_t),
    individualCs:wp.bool,queryCs:wp.array(dtype=scalar_t),referenceCs:wp.array(dtype=scalar_t),
    viscositySwitch:wp.bool,queryAlphas:wp.array(dtype=scalar_t),referenceAlphas:wp.array(dtype=scalar_t),
    explicitPressure:wp.bool,queryPressures:wp.array(dtype=scalar_t),referencePressures:wp.array(dtype=scalar_t),
    viscosityParams:DiffusionParameters,crkViscosityParams:Any,
    queryVelocityTensor:wp.array(dtype=matrix(shape=(Any,Any),dtype=scalar_t)),referenceVelocityTensor:wp.array(dtype=matrix(shape=(Any,Any),dtype=scalar_t)),
    calculateDudt:wp.bool,retainPairs:wp.bool,
    half:wp.array(dtype=vector(length=Any,dtype=scalar_t)),finalHalf:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    dt:wp.array(dtype=scalar_t),gamma:scalar_t,weight:scalar_t,add:wp.bool,reduce:wp.bool,
    work:wp.array(dtype=vector(length=Any,dtype=scalar_t)),materialTable:MaterialTable,
    queryMaterials:wp.array(dtype=wp.int32),referenceMaterials:wp.array(dtype=wp.int32),
    rowStart:wp.int32, rate:wp.array(dtype=scalar_t),
):
    i=wp.tid()
    rate[i]=_crkWorkRow(i,0,1,
        queryState, referenceState, domainState, useAdjacency, adjacencyState, gridState, correctionData,
        kernelProperties, queryVelocities, referenceVelocities, queryEnergies, referenceEnergies, individualCs,
        queryCs, referenceCs, viscositySwitch, queryAlphas, referenceAlphas, explicitPressure, queryPressures,
        referencePressures, viscosityParams, crkViscosityParams, queryVelocityTensor, referenceVelocityTensor,
        calculateDudt, retainPairs, half, finalHalf, dt, gamma, weight, add, reduce, work, materialTable,
        queryMaterials, referenceMaterials, rowStart
    )


@wp.kernel
def _crkWorkKernelTiled(
    queryState:Any,referenceState:Any,domainState:domainData,
    useAdjacency:wp.bool,adjacencyState:adjacencyData,gridState:gridData,correctionData:Any,
    kernelProperties:kernelState,
    queryVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),referenceVelocities:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    queryEnergies:wp.array(dtype=scalar_t),referenceEnergies:wp.array(dtype=scalar_t),
    individualCs:wp.bool,queryCs:wp.array(dtype=scalar_t),referenceCs:wp.array(dtype=scalar_t),
    viscositySwitch:wp.bool,queryAlphas:wp.array(dtype=scalar_t),referenceAlphas:wp.array(dtype=scalar_t),
    explicitPressure:wp.bool,queryPressures:wp.array(dtype=scalar_t),referencePressures:wp.array(dtype=scalar_t),
    viscosityParams:DiffusionParameters,crkViscosityParams:Any,
    queryVelocityTensor:wp.array(dtype=matrix(shape=(Any,Any),dtype=scalar_t)),referenceVelocityTensor:wp.array(dtype=matrix(shape=(Any,Any),dtype=scalar_t)),
    calculateDudt:wp.bool,retainPairs:wp.bool,
    half:wp.array(dtype=vector(length=Any,dtype=scalar_t)),finalHalf:wp.array(dtype=vector(length=Any,dtype=scalar_t)),
    dt:wp.array(dtype=scalar_t),gamma:scalar_t,weight:scalar_t,add:wp.bool,reduce:wp.bool,
    work:wp.array(dtype=vector(length=Any,dtype=scalar_t)),materialTable:MaterialTable,
    queryMaterials:wp.array(dtype=wp.int32),referenceMaterials:wp.array(dtype=wp.int32),
    rowStart:wp.int32, rate:wp.array(dtype=scalar_t),
):
    i,lane=wp.tid()
    partial=_crkWorkRow(i,lane,wp.block_dim(),
        queryState, referenceState, domainState, useAdjacency, adjacencyState, gridState, correctionData,
        kernelProperties, queryVelocities, referenceVelocities, queryEnergies, referenceEnergies, individualCs,
        queryCs, referenceCs, viscositySwitch, queryAlphas, referenceAlphas, explicitPressure, queryPressures,
        referencePressures, viscosityParams, crkViscosityParams, queryVelocityTensor, referenceVelocityTensor,
        calculateDudt, retainPairs, half, finalHalf, dt, gamma, weight, add, reduce, work, materialTable,
        queryMaterials, referenceMaterials, rowStart
    )
    total=laneSum(partial)
    if lane==0:rate[i]=total


# The scalar pair sweep is register-heavy (149 registers/thread in the 3D
# FP32 CUDA profile). 128-thread blocks avoid the 256-thread occupancy cliff
# on bounded row chunks without changing per-row arithmetic or traversal.
_SPEC=OperatorSpec(blockDim=128,rowChunked=True,kernel=_crkWorkKernel,tiledKernel=_crkWorkKernelTiled,defaultNeighborLanes=1,outputs=(OutputSpec(dtype=scalar_t,shape=ShapeOf.QUERY),),extras=_CRK_ACCEL.extras+(
    ExtraSpec('half',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('finalHalf',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('dt',ExtraKind.TENSOR,RowRole.REPLICATED),
    ExtraSpec('gamma',ExtraKind.SCALAR),ExtraSpec('weight',ExtraKind.SCALAR),ExtraSpec('add',ExtraKind.SCALAR),ExtraSpec('reduce',ExtraKind.SCALAR),
    ExtraSpec('work',ExtraKind.CHUNK_TENSOR,lambda ctx,e: RowRole.REPLICATED if e['reduce'] else RowRole.CHUNK),ExtraSpec('materialTable',ExtraKind.SCALAR),
    ExtraSpec('queryMaterials',ExtraKind.TENSOR,RowRole.QUERY),ExtraSpec('referenceMaterials',ExtraKind.TENSOR,RowRole.REFERENCE),ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START)))


# Keep the large flat-list default; bounded chunks use the cooperative variant.
_CHUNK_WORK_SPEC = replace(_SPEC, defaultNeighborLanes=32)

