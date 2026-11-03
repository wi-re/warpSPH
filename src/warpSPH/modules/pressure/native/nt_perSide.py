"""Per-side pressure and conjugate work on native CSR/owned rows."""
from warpSPHCore import CompactHashMap
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._row_dispatch import spec,output
from warpSPHCore.autograd import RowRole,launchOperator
from ....native._build import build


def _launch(ctx,e):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    fields=[q.densities,r.densities,e['queryVelocities'],e['referenceVelocities'],e['queryPressures'],e['referencePressures'],
            e['queryOmegas'] if e['useOmega'] else None,e['referenceOmegas'] if e['useOmega'] else None]
    check_execution(*fields)
    fields=[v.contiguous() if v is not None else None for v in fields]
    g=prepare_geometry(q,r,ctx.domain)
    a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    return tuple(build().per_side_pressure(inputs,fields,ctx.properties.kernel.value,ctx.properties.operationMode.value,e['rowStart']))


def launch(ctx,**extras):
    roles={k:RowRole.QUERY if k.startswith('query') else RowRole.REFERENCE for k in extras if k!='useOmega'}
    roles.update(useOmega=None,rowStart=RowRole.ROW_START)
    declaration=spec('frontend.native.computePerSidePressure',_launch,
        (output(lambda ctx,e:(ctx.domain.dim,)),output()),roles)
    return launchOperator(declaration,ctx,**extras,rowStart=0)
