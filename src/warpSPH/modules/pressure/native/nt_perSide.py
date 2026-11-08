"""Per-side pressure and conjugate work on native CSR/owned rows."""
import torch
from warpSPHCore import CompactHashMap,AdjacencyList
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._row_dispatch import spec,output
from warpSPHCore.autograd import RowRole,launchOperator
from ....native._build import build


def _launch(ctx,e):
    from .nt_products_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from warpSPHCore.native._options import normalization_factor
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    fields=[q.densities,r.densities,e['queryVelocities'],e['referenceVelocities'],e['queryPressures'],e['referencePressures'],e['queryOmegas'] if e['useOmega'] else None,e['referenceOmegas'] if e['useOmega'] else None]
    check_execution(*fields,r.masses,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    options=Options(normalization_factor(ctx.properties,ctx.domain.dim),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections,e.get('queryOmegas'),e.get('referenceOmegas')),used=(*inputs,*fields))


def launch(ctx,**extras):
    roles={k:RowRole.QUERY if k.startswith('query') else RowRole.REFERENCE for k in extras if k!='useOmega'}
    roles.update(useOmega=None,rowStart=RowRole.ROW_START)
    declaration=spec('frontend.native.computePerSidePressure',_launch,
        (output(lambda ctx,e:(ctx.domain.dim,)),output()),roles)
    return launchOperator(declaration,ctx,**extras,rowStart=0)
