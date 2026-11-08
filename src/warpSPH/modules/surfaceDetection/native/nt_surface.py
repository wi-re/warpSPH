"""Surface detection with ordered strict winners and two-pass Barecasco physics."""
from dataclasses import replace
from warpSPHCore import CompactHashMap,AdjacencyList
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraSpec,ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e,mode=0):
    if mode==0:return _cover(ctx,e)
    if mode==5:return _inherit(ctx,e)
    if mode==3:return _bare_normal(ctx,e)
    if mode==2:return _dilate_mask(ctx,e)
    if mode in (1,4):return _count_rows(ctx,e,mode)
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    fields=[getattr(crk,'A',None),getattr(crk,'B',None),e.get('coverAxes'),
        e.get('queryFreeSurfaceMask',e.get('freeSurfaceMask')),e.get('queryNormals',e.get('surfaceNormals')),
        e.get('referenceFreeSurfaceMask'),e.get('referenceNormals')]
    check_execution(*fields);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    scalar,vector=build().surface_rows(inputs,fields,normalization,float(e.get('halfAngle',e.get('barecascoThreshold',0.))),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('rowStart',0)))
    return vector if mode==0 else ((vector,scalar) if mode==3 else ((scalar,vector) if mode==5 else scalar))


def _cover(ctx,e):
    from .nt_cover_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    import torch
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    check_execution(r.masses,allow_reverse=True,allow_forward=True)
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,grid)
    return _unused_gradients(result,(q,r,ctx.corrections),used=inputs)


def _inherit(ctx,e):
    from .nt_nearest_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    import torch
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    fields=[e[name] for name in ('queryFreeSurfaceMask','referenceFreeSurfaceMask','queryNormals','referenceNormals')]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    check_execution(r.masses,allow_reverse=True,allow_forward=True)
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))


def _bare_normal(ctx,e):
    from .nt_bare_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    import torch
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    crk=ctx.corrections.crk[0] if isinstance(ctx.corrections.crk,tuple) else ctx.corrections.crk
    L=ctx.corrections.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    fields=[*(getattr(crk,name) if crk is not None else None for name in ('A','B','gradA','gradB')),L]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    check_execution(r.masses,allow_reverse=True,allow_forward=True)
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    options=Options(normalization,float(e.get('barecascoThreshold',0.)),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,bool(e.get('samePositions',q.positions is r.positions)),int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))


def _dilate_mask(ctx,e):
    from .nt_dilate_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    import torch
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    crk=ctx.corrections.crk[0] if isinstance(ctx.corrections.crk,tuple) else ctx.corrections.crk
    fields=[getattr(crk,'A',None),getattr(crk,'B',None),e['freeSurfaceMask'],r.densities]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    check_execution(r.masses,allow_reverse=True,allow_forward=True)
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,normalization,any(v is not None for v in ctx.corrections.volumes),int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))


def _count_rows(ctx,e,mode):
    from .nt_count_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    import torch
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    fields=[getattr(crk,'A',None),getattr(crk,'B',None),e.get('coverAxes') if mode==1 else e.get('surfaceNormals'),r.densities]
    check_execution(*fields,allow_reverse=True,allow_forward=True);fields=[None if x is None else x.contiguous() for x in fields]
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    check_execution(r.masses,allow_reverse=True,allow_forward=True)
    from warpSPHCore.native._options import normalization_factor
    normalization=normalization_factor(ctx.properties,ctx.domain.dim)
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,normalization,any(x is not None for x in c.volumes),mode,float(e.get('halfAngle',0.)),int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,c),used=(*inputs,*fields))


def _cone(ctx,e):return _launch(ctx,e,1)
def _dilate(ctx,e):return _launch(ctx,e,2)
def _barecasco(ctx,e):return _launch(ctx,e,3)
def _maronne(ctx,e):return _launch(ctx,e,4)
def _nearest(ctx,e):return _launch(ctx,e,5)


def native_spec(original,mode=0):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name.startswith('query') or e.name in ('coverAxes','surfaceNormals') else RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    extras+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    scalar=output();vector=output(lambda ctx,e:(ctx.domain.dim,))
    outputs=(vector,) if mode==0 else ((vector,scalar) if mode==3 else ((scalar,vector) if mode==5 else (scalar,)))
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,(_launch,_cone,_dilate,_barecasco,_maronne,_nearest)[mode]),tiledKernel=None,
        outputs=outputs,extras=extras,rowChunked=True,queryOnlyCRK=True)
