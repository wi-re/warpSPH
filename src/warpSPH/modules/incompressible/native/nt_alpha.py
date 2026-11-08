"""Native alpha products preserve the inherited explicit-CSR scope."""
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency


def launch(ctx,e):
    from .nt_alpha_ad import Options,apply
    from warpSPHCore.native._topology import CSRTopology
    from warpSPHCore.native._options import normalization_factor
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    if ctx.adjacency is None or isinstance(ctx.adjacency,CompactHashMap):
        raise NotImplementedError('Native alpha requires explicit CSR/owned rows; the legacy per-cell squared-sum grid policy is not qualified')
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections;crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    L=c.renorm.renormalizationMatrices if hasattr(c.renorm,'renormalizationMatrices') else c.renorm
    fields=[q.masses,*(getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB')),L,e['queryApparentAreas'],e['referenceApparentAreas']]
    check_execution(*fields,r.masses,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,normalization_factor(ctx.properties,ctx.domain.dim),0,0.,0,0,CSRTopology(a))
    result=apply(options,inputs,fields,())
    return _unused_gradients(result,(q,r,c),used=(*inputs,*fields))
