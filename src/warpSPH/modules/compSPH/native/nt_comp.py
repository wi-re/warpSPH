"""CompSPH force, gather/configured-support heating and compatible pair work."""
from dataclasses import replace
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraSpec,ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    omegas=c.gradH
    if hasattr(omegas,'queryOmegas'):
        qo=omegas.queryOmegas;ro=omegas.referenceOmegas if omegas.referenceOmegas is not None else qo
    else:qo,ro=omegas if isinstance(omegas,tuple) else (omegas,omegas)
    def optional(name,switch):return e[name] if e[switch] else None
    fields=[q.masses,q.densities,r.densities,volume,
        *(getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB')),
        L,qo,ro,e['queryVelocities'],e['referenceVelocities'],
        optional('queryCs','individualCs'),optional('referenceCs','individualCs'),
        optional('queryAlphas','viscositySwitch'),optional('referenceAlphas','viscositySwitch'),
        optional('queryPressures','explicitPressure'),optional('referencePressures','explicitPressure'),
        e.get('half'),e.get('finalHalf'),e.get('dt'),e.get('work')]
    check_execution(r.masses,*fields)
    fields=[f.contiguous() if f is not None and k!=22 else f for k,f in enumerate(fields)]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    p=e['conductivityParams'];normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    params=[p.c_s,p.C_l,p.C_q,p.Cu_l,p.Cu_q,e.get('gamma',5/3),e.get('weight',1),normalization]
    flags=[p.viscosityTerm,p.betaMode,p.riemannSolver,p.scaleBeta,p.monaghanSwitch,p.correctXi,0]
    result=build().comp_force(inputs,fields,list(map(float,params)),list(map(int,flags)),ctx.properties.kernel.value,
        ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,e.get('rowStart',0),e.get('calculateDudt',False),e.get('retainPairs',False),e.get('add',False),e.get('reduce',False))
    return result[3] if mode else tuple(result)


def _products(ctx,e,mode=0):
    if mode==1:
        from .nt_work_ad import Options,apply
    elif mode==2:
        from .nt_raw_heating_ad import Options,apply
    else:
        from .nt_comp_ad import Options,apply
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    omegas=c.gradH
    if hasattr(omegas,'queryOmegas'):
        qo=omegas.queryOmegas;ro=omegas.referenceOmegas if omegas.referenceOmegas is not None else qo
    else:qo,ro=omegas if isinstance(omegas,tuple) else (omegas,omegas)
    def optional(name,switch):return e[name] if e[switch] or (mode==1 and name in ('queryPressures','referencePressures')) else None
    fields=[q.masses,q.densities,r.densities,volume,
        *(getattr(crk,k) if crk is not None else None for k in ('A','B','gradA','gradB')),
        L,qo,ro,e['queryVelocities'],e['referenceVelocities'],
        optional('queryCs','individualCs'),optional('referenceCs','individualCs'),
        optional('queryAlphas','viscositySwitch'),optional('referenceAlphas','viscositySwitch'),
        optional('queryPressures','explicitPressure'),optional('referencePressures','explicitPressure'),
        e.get('half'),e.get('finalHalf'),e.get('dt'),e.get('work')]
    fields.extend((e['queryEnergies'],e['referenceEnergies']))
    check_execution(r.masses,*fields,allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    p=e['conductivityParams'];normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    params=tuple(float(v) for v in (p.c_s,p.C_l,p.C_q,p.Cu_l,p.Cu_q,e.get('gamma',5/3),e.get('weight',1),normalization))
    flags=tuple(int(v) for v in (p.viscosityTerm,p.betaMode,p.riemannSolver,p.scaleBeta,p.monaghanSwitch,p.correctXi,int(e['explicitPressure']) if mode==1 else 0))
    if mode==1:
        tail=(int(e.get('rowStart',0)),bool(e.get('add',False)),bool(e.get('reduce',False)),CSRTopology(a))
    elif mode==2:
        from warpSPHCore.autograd.lanes import neighborLanes
        from ..dudt import _COMPSPH_DUDT
        lanes=neighborLanes(default=_COMPSPH_DUDT.defaultNeighborLanes) if q.positions.is_cuda else 1
        tail=(lanes,CSRTopology(a))
    else:
        tail=(bool(e.get('calculateDudt',False)),bool(e.get('retainPairs',False)),CSRTopology(a))
    result=apply(Options(params,flags,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,*tail),inputs,fields)
    return _unused_gradients(result,(q,r,c,e['queryEnergies'],e['referenceEnergies']),used=(*inputs,*fields))


def _force(ctx,e):return _products(ctx,e)
def _work(ctx,e):return _products(ctx,e,1)
def _heating(ctx,e):return _products(ctx,e,2)


def native_spec(original,mode=0):
    vector=output(lambda ctx,e:(ctx.domain.dim,));scratch=replace(vector,shape=1,chunkScratch=True)
    outs=(vector,scratch,scratch,output()) if mode==0 else (output(),)
    return replace(original,kernel=Kernel('frontend.native.comp.'+('force','work','heating')[mode],(_force,_work,_heating)[mode]),
        tiledKernel=None,outputs=outs,rowChunked=True,queryOnlyCRK=True)


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    vector = output(lambda ctx, e: (ctx.domain.dim,))
    scratch = replace(vector, shape=1, chunkScratch=True)
    outputs = (vector, scratch, scratch, output()) if mode == 0 else (output(),)
    return OperatorSpec(kernel=Kernel('frontend.native.comp.' + ('force', 'work', 'heating')[mode],
                                     (_force, _work, _heating)[mode]),
                        outputs=outputs, extras=extras, rowChunked=True, queryOnlyCRK=True)
