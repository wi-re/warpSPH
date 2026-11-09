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
from ....native._grid import borrow_grid


def _launch(ctx,e):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    positions=e['queryPositions'];n=len(positions)
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    corrections=[getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB')]
    if any(x is not None and len(x)<n for x in (*corrections,L)):
        raise ValueError('Liu query positions exceed the available query correction prefix')
    # Observation points have no physical query kind or support. Liu uses
    # scatter support and filters reference kinds only, even when n > nr.
    q=SimpleNamespace(positions=positions,supports=positions.new_ones(n),
        kinds=torch.zeros(n,device=positions.device,dtype=torch.int32))
    fields=[None,r.densities,None,volume,
        *(x[:n] if x is not None else None for x in corrections),L[:n] if L is not None else None,
        e.get('referenceQuantities'),e.get('queryVelocities'),e.get('referenceVelocities'),e.get('referenceOffsets')]
    check_execution(*fields,r.masses,e.get('queryPositions'),allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if isinstance(adjacency,AdjacencyList) and adjacency.numRows>len(q.supports):
        adjacency=replace(adjacency,paddedI=None,numNeighbors=adjacency.numNeighbors[:n],edgeOffsets=adjacency.edgeOffsets[:n],numRows=n)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,replace(ctx.properties,supportMode=SupportScheme.Scatter),adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    from .nt_liu_ad import Options,apply
    from warpSPHCore.native._topology import CSRTopology
    topology=CSRTopology(ctx.adjacency) if isinstance(ctx.adjacency,AdjacencyList) else None
    options=Options(normalization,ctx.properties.kernel.value,SupportScheme.Scatter.value,ctx.properties.operationMode.value,width,radius,len(grid),topology)
    result=apply(options,inputs,fields,grid)
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    return _unused_gradients(result,(ctx.query,r,c),used=(*inputs,*fields))


def native_spec(original):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name in ('queryPositions','queryVelocities','queryOffsets') else RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    return replace(original,kernel=Kernel(original.kernel.key if original.kernel.key.startswith('frontend.native.') else 'frontend.native.'+original.kernel.key,_launch),tiledKernel=None,outputs=(output(),output(lambda ctx,e:(ctx.domain.dim+1,)),output(lambda ctx,e:(ctx.domain.dim+1,ctx.domain.dim+1)),output(dtype=torch.int32)),extras=extras,rowChunked=True,queryOnlyCRK=True)


def declaration(extras):
    from warpSPHCore.autograd import OperatorSpec
    return native_spec(OperatorSpec(kernel=Kernel('frontend.native.liu.matrices', _launch), outputs=(), extras=extras))
