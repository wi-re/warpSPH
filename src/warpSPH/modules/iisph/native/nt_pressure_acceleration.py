"""IISPH pressure-force products preserve fluid gates and global pressure/wall fields."""
import torch
from warpSPHCore import AdjacencyList
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency


def launch(ctx,e):
    from .nt_pressure_acceleration_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from warpSPHCore.native._options import normalization_factor
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;fields=[e[k] for k in ('restVolumes','densityRatio','gradientSum','wallGradient','contactPressure','normalizedPressure')]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    # Operation direction is ignored; query/reference kind-0 gates are literal.
    # Query pressure and wall fields use local query index plus rowStart.
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,0,normalization_factor(ctx.properties,ctx.domain.dim),int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))
