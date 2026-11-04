"""Native boundary row maps sharing core CRK/radial evaluation."""
from dataclasses import replace
from types import SimpleNamespace
import torch
from warpSPHCore import CompactHashMap,SupportScheme,AdjacencyList
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    positions=e['queryPositions'];n=len(positions)
    if n>len(q.supports):raise ValueError('Liu query positions exceed the available query correction/particle prefix')
    q=SimpleNamespace(positions=positions,supports=q.supports[:n],masses=q.masses[:n],densities=q.densities[:n],kinds=q.kinds[:n])
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    fields=[q.densities,r.densities,q.masses,volume,
        *(getattr(crk,k)[:len(q.supports)] if crk is not None else None for k in ('A','B','gradA','gradB')),L[:len(q.supports)] if L is not None else None,
        e.get('referenceQuantities'),e.get('queryVelocities'),e.get('referenceVelocities'),e.get('referenceOffsets')]
    check_execution(*fields,e.get('queryPositions'));fields=[f.contiguous() if f is not None else None for f in fields]
    adjacency=ctx.adjacency
    if isinstance(adjacency,AdjacencyList) and adjacency.numRows>len(q.supports):
        adjacency=replace(adjacency,paddedI=None,numNeighbors=adjacency.numNeighbors[:n],edgeOffsets=adjacency.edgeOffsets[:n],numRows=n)
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,replace(ctx.properties,supportMode=SupportScheme.Scatter),None if isinstance(adjacency,CompactHashMap) else adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    return tuple(build().liu_rows(inputs,fields,normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value))


def native_spec(original):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name in ('queryPositions','queryVelocities','queryOffsets') else RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,_launch),tiledKernel=None,outputs=(output(),output(lambda ctx,e:(ctx.domain.dim+1,)),output(lambda ctx,e:(ctx.domain.dim+1,ctx.domain.dim+1)),output(dtype=torch.int32)),extras=extras,rowChunked=True,queryOnlyCRK=True)
