"""Native pressure-volume sums and conservative per-side force/work."""
from dataclasses import replace
from warpSPHCore import CompactHashMap,AdjacencyList
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    names=('queryVelocities','referenceVelocities','queryWeights','referenceWeights','queryFactors','referenceFactors','queryGradH','referenceGradH')
    fields=[q.masses,*[e.get(name) for name in names]]
    if mode==0:fields[4]=e['weights']
    check_execution(*fields,allow_reverse=mode in (0,1),allow_forward=mode in (0,1))
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=mode in (0,1),allow_forward=mode in (0,1))
    grid=[];width=0.;radius=0
    if mode in (0,1):
        from ....native._grid import borrow_grid
        grid,width,radius=borrow_grid(ctx.adjacency,allow_reverse=True,allow_forward=True)
        if ctx.adjacency is None:
            import torch
            from warpSPHCore.radiusSearch import buildCompactHashMap
            with torch.no_grad():adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
            grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    if mode in (0,1):
        if mode==0:from .nt_pressure_sums_ad import Options,apply
        else:from .nt_pressure_force_ad import Options,apply
        from warpSPHCore.native._topology import CSRTopology
        from ...adaptiveSupport.native.nt_support import _unused_gradients
        check_execution(r.masses,allow_reverse=True,allow_forward=True)
        args=(normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value)
        if mode==1:args=(*args,int(e.get('rowStart',0)))
        options=Options(*args,width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
        result=apply(options,inputs,fields,grid)
        return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))
    return tuple(build().pesph_rows(inputs,fields,normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('rowStart',0))))


def _force(ctx,e):return _launch(ctx,e,1)


def native_spec(original,mode=0):
    key = original.kernel.key if isinstance(original.kernel,Kernel) else 'frontend.native.'+original.kernel.key
    return replace(original,kernel=Kernel(key,(_launch,_force)[mode]),tiledKernel=None,
        outputs=tuple(output() for _ in range(5)) if mode==0 else (output(lambda ctx,e:(ctx.domain.dim,)),output()),rowChunked=True,queryOnlyCRK=True)


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    name = ('_pressureSums', '_pressureForce')[mode]
    return OperatorSpec(kernel=Kernel('frontend.native.' + name, (_launch, _force)[mode]),
        outputs=tuple(output() for _ in range(5)) if mode == 0 else (output(lambda ctx, e: (ctx.domain.dim,)), output()),
        extras=extras, rowChunked=True, queryOnlyCRK=True)
