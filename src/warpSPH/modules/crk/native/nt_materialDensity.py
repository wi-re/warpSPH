"""Material density policies on core native CSR/owned rows."""
from warpSPHCore.native._inputs import prepare_geometry, prepare_adjacency
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._row_dispatch import spec, output
from warpSPHCore.autograd import RowRole, launchOperator
from .nt_materialDensity_ad import Options,apply


def _launch(ctx, e):
    q = ctx.query
    r = q if ctx.reference is None else ctx.reference
    state = ctx.corrections.crk
    state = state[0] if isinstance(state, tuple) else state
    qv, rv = ctx.corrections.volumes
    rv = qv if rv is None else rv
    fields = [q.masses, rv, state.A, state.B, e['queryIds'], e['referenceIds']]
    check_execution(*fields,r.masses,allow_reverse=True,allow_forward=True)
    fields = [v.contiguous() for v in fields]
    g = prepare_geometry(q, r, ctx.domain,allow_reverse=True,allow_forward=True)
    from warpSPHCore import CompactHashMap
    # A Warp compact grid is a backend-specific search object. Rebuild native
    # topology from the same input-order populations rather than read Warp data.
    adjacency = None if isinstance(ctx.adjacency, CompactHashMap) else ctx.adjacency
    a = prepare_adjacency(q, r, ctx.domain, ctx.properties, adjacency) if adjacency is not None else None
    inputs = [*g[:4], r.masses, q.kinds, r.kinds, *g[4:],
              *( (a.edgeOffsets,a.numNeighbors,a.paddedJ) if a is not None else (None,None,None) ), None, None, None, None]
    result=apply(Options(ctx.properties.kernel.value,e['policy']),inputs,fields)
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))


def material_density(ctx, ids, policy):
    declaration = spec('frontend.native.crk.materialDensity', _launch, (output(),),
        dict(queryIds=RowRole.QUERY, referenceIds=RowRole.REFERENCE, policy=None))
    return launchOperator(declaration, ctx, queryIds=ids, referenceIds=ids, policy=policy)
