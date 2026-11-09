"""Native raw/sample shifts, characteristic velocity and implicit pair terms."""
from dataclasses import replace
from ctypes import c_float
import torch
from warpSPHCore import CompactHashMap
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraSpec,ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e,mode):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    fields=[q.densities if mode!=2 else None,r.densities if mode!=2 else None,
        volume if mode==1 and e.get('volumeWeighted',False) else None,
        *(getattr(crk,k) if crk is not None and mode!=2 else None for k in ('A','B','gradA','gradB')),
        L if mode==1 else None,e.get('queryVelocities'),e.get('referenceVelocities')]
    check_execution(*fields,r.masses if mode!=2 else None)
    fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain)
    a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    # The sampling Warp ABI declares R/rho0 as float (FP32), even in an FP64
    # process. Preserve that conversion rather than changing its pair law.
    scalar=lambda value:c_float(float(value)).value if mode==1 else float(value)
    values=[scalar(e.get('R',.25)),float(e.get('W0',1.)),scalar(e.get('rho0',1.)),normalization]
    flags=[mode,int(e.get('n',4)),int(e.get('rowStart',0)),int(e.get('volumeWeighted',False))]
    return build().shifting(inputs,fields,values,flags,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value)


def _raw(ctx,e):
    from .nt_raw_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore import AdjacencyList
    from warpSPHCore.native._topology import CSRTopology
    from warpSPHCore.native._options import normalization_factor
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    fields=[q.densities,r.densities,*(getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB'))]
    check_execution(*fields,r.masses,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,float(e['R']),int(e['n']),float(e['W0']),normalization_factor(ctx.properties,ctx.domain.dim),int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,c),used=(*inputs,*fields))
def _sample(ctx,e):
    from .nt_sample_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore import AdjacencyList
    from warpSPHCore.native._topology import CSRTopology
    from warpSPHCore.native._options import normalization_factor
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    L=c.renorm.renormalizationMatrices if hasattr(c.renorm,'renormalizationMatrices') else c.renorm
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    fields=[q.densities,r.densities,*(getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB')),L,volume]
    check_execution(*fields,r.masses,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    scalar=lambda x:c_float(float(x)).value
    # Dead controller arithmetic only reaches query-support adjoints. Avoid a
    # new scalar-tensor readback in ordinary primal shifting/capture.
    support_active=(torch.is_grad_enabled() and q.supports.requires_grad) or torch.autograd.forward_ad.unpack_dual(q.supports).tangent is not None
    CFL=scalar(e['CFL']) if support_active else 0.
    Mach=scalar(e['c_max']) if support_active and e['computeMach'] else scalar(.1)
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,scalar(e['R']),int(e['n']),scalar(e['rho0']),CFL,Mach,bool(e.get('volumeWeighted',False)),normalization_factor(ctx.properties,ctx.domain.dim),int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,c),used=(*inputs,*fields))
def _velocity(ctx,e):
    from .nt_velocity_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore import AdjacencyList
    from warpSPHCore.native._topology import CSRTopology
    from warpSPHCore.native._options import normalization_factor
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    normalization_factor(ctx.properties,ctx.domain.dim)
    fields=[e['queryVelocities'],e['referenceVelocities']]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=ctx.adjacency
    if adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
    grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    options=Options(ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))


def native_spec(original,mode):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name=='queryVelocities' else RowRole.REFERENCE)
        if e.name in ('queryVelocities','referenceVelocities') else e for e in original.extras)
    if not any(e.name == 'rowStart' for e in extras):
        extras+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    return replace(original,kernel=Kernel(original.kernel.key if original.kernel.key.startswith('frontend.native.') else 'frontend.native.'+original.kernel.key,(_raw,_sample,_velocity)[mode]),
        tiledKernel=None,outputs=(output() if mode==2 else output(lambda ctx,e:(ctx.domain.dim,)),),
        extras=extras,rowChunked=True,queryOnlyCRK=True)


def pairs(state,domain,kernel,adjacency):
    """Manual detached K/J/H values; the public Warp helper has no AD bridge."""
    ids=adjacency.livePairs(backend='native')
    fields=[state.positions,state.supports,domain.min,domain.max,domain.periodic,*ids]
    check_execution(*fields)
    return tuple(build().shifting_pairs([f.contiguous() for f in fields],kernel.value))


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    return native_spec(OperatorSpec(kernel=Kernel('frontend.native.shift.'+str(mode), (_raw, _sample, _velocity)[mode]),
        outputs=(), extras=extras, rowChunked=True), mode)
