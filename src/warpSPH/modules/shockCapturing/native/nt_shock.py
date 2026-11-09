"""Native shock matrices, signal maxima, entropy dissipation and Wadsley sums."""
from dataclasses import replace
import torch
from warpSPHCore import CompactHashMap,AdjacencyList,OperationProperties,KernelFunctions,SPHContext,Corrections
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output,spec
from warpSPHCore.autograd import ExtraSpec,ExtraKind,RowRole,launchOperator
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    def sound(prefix):return e.get(prefix+'Cs') if e.get('individualCs',True) else None
    fields=[q.densities if mode==3 else None,r.densities if mode in (0,3) else None,volume if mode==0 else None,
        *(getattr(crk,k) if crk is not None and mode==0 else None for k in ('A','B','gradA','gradB')),L if mode==0 else None,
        e.get('queryVelocities'),e.get('referenceVelocities'),sound('query'),sound('reference'),
        e.get('queryAlphas'),e.get('referenceAlphas'),e.get('queryPressures'),e.get('referencePressures'),e.get('queryEntropies'),e.get('referenceEntropies'),e.get('ratio')]
    check_execution(*fields);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    params=[float(e.get('gamma',5/3)),normalization,torch.finfo(q.positions.dtype).tiny]
    return build().shock_rows(inputs,fields,params,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('rowStart',0)))


def _matrix(ctx,e):
    # The frontend moment is exactly -Covariance, including volume fallback,
    # query-side CRK, renormalization and unused grad-h dependencies.
    from warpSPHCore import WarpOperation
    from warpSPHCore.coreOperations.native.wrapper import sphOperation
    c=ctx.corrections
    return -sphOperation(ctx.query,replace(ctx.properties,operation=WarpOperation.Covariance),
        ctx.domain,queryVolumes=c.volumes[0],referenceVolumes=c.volumes[1],
        adjacency=ctx.adjacency,referenceParticles=ctx.reference,crkState=c.crk,
        gradHState=c.gradH,renormalizationState=c.renorm,backend='native')


def _signal(ctx,e,mode=1):
    from .nt_vsig_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    fields=[None]*19
    individual=e.get('individualCs',True)
    fields[8:12]=[e['queryVelocities'],e['referenceVelocities'],e['queryCs'] if individual else None,e['referenceCs'] if individual else None]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections,e.get('queryCs'),e.get('referenceCs')),used=(*inputs,*fields))
def _vsig(ctx,e):return _signal(ctx,e,1)
def _vmax(ctx,e):return _signal(ctx,e,2)
def _entropy(ctx,e):
    from .nt_entropy_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    fields=[q.densities,r.densities,None,None,None,None,None,None,
        *(e[name] for name in ('queryVelocities','referenceVelocities','queryCs','referenceCs','queryAlphas','referenceAlphas','queryPressures','referencePressures','queryEntropies','referenceEntropies')),None]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    options=Options((float(e['gamma']),normalization,torch.finfo(q.positions.dtype).tiny),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))
def _mean(ctx,e):return _launch(ctx,e,4)


def native_spec(original,mode=0):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name.startswith('query') else RowRole.REFERENCE)
        if e.kind is ExtraKind.TENSOR and e.rowRole is None else e for e in original.extras)
    if not any(e.name=='rowStart' for e in extras):extras+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    return replace(original,kernel=Kernel('frontend.native.shock.'+str(mode),(_matrix,_vsig,_vmax,_entropy)[mode]),tiledKernel=None,
        outputs=(output(lambda ctx,e:(ctx.domain.dim,ctx.domain.dim)) if mode==0 else output(),),extras=extras,rowChunked=True,queryOnlyCRK=True)


def point(V,gradP):
    check_execution(V,gradP)
    return tuple(build().shock_point(V.contiguous(),gradP.contiguous(),torch.finfo(V.dtype).tiny))


def mean(state,ratio,adjacency,domain):
    declaration=spec('frontend.native.shock.wadsleyMean',_mean,(output(),),{'ratio':RowRole.REFERENCE})
    ctx=SPHContext(state,OperationProperties(kernel=KernelFunctions.Wendland2),domain,adjacency,corrections=Corrections())
    return launchOperator(declaration,ctx,ratio=ratio)


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    shape = output(lambda ctx, e: (ctx.domain.dim, ctx.domain.dim)) if mode == 0 else output()
    result = OperatorSpec(kernel=Kernel('frontend.native.shock.' + str(mode), (_matrix, _vsig, _vmax, _entropy)[mode]),
                          outputs=(shape,), extras=extras, rowChunked=True, queryOnlyCRK=True)
    return native_spec(result, mode)
