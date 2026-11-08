"""Surface-aware pressure: frozen topology, corrected gradients and row quotient."""
import torch
from warpSPHCore import AdjacencyList
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._checks import check_execution


def _launch(ctx,e):
    from .nt_surface_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from warpSPHCore.native._options import normalization_factor
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    L=c.renorm.renormalizationMatrices if hasattr(c.renorm,'renormalizationMatrices') else c.renorm
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    fields=[q.densities,r.densities,*(getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB')),L,volume,e['queryPressures'],e['referencePressures']]
    check_execution(*fields,r.masses,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e['pressureTerm']),normalization_factor(ctx.properties,ctx.domain.dim),0,width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    mask=e['querySurfaceMask'] if e['queryMaskIsField'] else None
    result=apply(options,inputs,fields,mask,grid)
    return _unused_gradients(result,(q,r,c),used=(*inputs,*fields))
