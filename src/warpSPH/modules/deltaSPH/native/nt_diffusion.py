"""Native corrected delta diffusion/pressure adapters on core owned-row dispatch."""
from dataclasses import replace
import torch
from warpSPHCore import CompactHashMap
from warpSPHCore.native._inputs import prepare_geometry, prepare_adjacency
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._row_dispatch import Kernel, output
from ....native._build import build


def _launch(ctx,e,mode):
    q=ctx.query
    r=q if ctx.reference is None else ctx.reference
    c=ctx.corrections
    state=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    qv,rv=c.volumes
    rv=qv if rv is None else rv
    renorm=c.renorm
    if renorm is not None and hasattr(renorm,'renormalizationMatrices'):
        renorm=renorm.renormalizationMatrices
    if ctx.properties.calibrateNormalization or ctx.properties.positiveDivergence:
        raise NotImplementedError('Native delta operators do not support normalization calibration or positive divergence')
    scheme=int(e.get('densityScheme',e.get('pressureTerm',0)))
    fields=[q.densities,r.densities,rv,
            *(getattr(state,k) if state is not None else None for k in ('A','B','gradA','gradB')),
            renorm,
            e.get('queryGradRho') if mode==0 and scheme in (1,4) else None,
            e.get('referenceGradRho') if mode==0 and scheme in (1,4) else None,
            e.get('queryGradRhoL') if mode==0 and scheme in (0,3,5) else None,
            e.get('referenceGradRhoL') if mode==0 and scheme in (0,3,5) else None,
            e.get('queryField') if e.get('useField',False) else None,
            e.get('referenceField') if e.get('useField',False) else None,
            e.get('queryVelocities'),e.get('referenceVelocities'),
            e.get('queryGravity') if mode==0 and scheme==7 else None,
            e.get('queryPressures'),e.get('referencePressures')]
    check_execution(*fields)
    fields=[v.contiguous() if v is not None else None for v in fields]
    geometry=prepare_geometry(q,r,ctx.domain)
    a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    parameters=[float(e.get(k,default)) for k,default in (('rho0',1),('c0',1),('alpha',.01),('c_s',1),('nu',.001))]
    flags=[mode,scheme,int(e.get('inviscid',False)),int(e.get('approachOnly',False)),int(e.get('morris',False)),0,int(e.get('queryMaskIsField',False))]
    mask=e.get('querySurfaceMask') if flags[6] else None
    if mask is not None:mask=mask.contiguous()
    return build().delta_operator(inputs,fields,mask,parameters,flags,ctx.properties.kernel.value,
                                   ctx.properties.supportMode.value,ctx.properties.operationMode.value)


def _products(ctx,e,mode):
    from .nt_density_ad import Options,apply
    from ....native._grid import borrow_grid
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    state=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    qv,rv=c.volumes;rv=qv if rv is None else rv
    renorm=c.renorm
    if renorm is not None and hasattr(renorm,'renormalizationMatrices'):renorm=renorm.renormalizationMatrices
    scheme=int(e['densityScheme']) if mode==0 else 0
    fields=[q.densities,r.densities,rv,*(getattr(state,k) if state is not None else None for k in ('A','B','gradA','gradB')),renorm,
        e.get('queryGradRho') if mode==0 and scheme in (1,4) else None,e.get('referenceGradRho') if mode==0 and scheme in (1,4) else None,
        e.get('queryGradRhoL') if mode==0 and scheme in (0,3,5) else None,e.get('referenceGradRhoL') if mode==0 and scheme in (0,3,5) else None,
        e.get('queryField') if mode==0 and e['useField'] else None,e.get('referenceField') if mode==0 and e['useField'] else None,e.get('queryVelocities') if mode==1 else None,e.get('referenceVelocities') if mode==1 else None,
        e.get('queryGravity') if mode==0 and scheme==7 else None,None,None]
    check_execution(r.masses,*fields,allow_reverse=True,allow_forward=True)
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
    parameters=tuple(float(e.get(k,default)) for k,default in (('rho0',1),('c0',1),('alpha',.01),('c_s',1),('nu',.001)))
    flags=(mode,scheme,int(e.get('inviscid',False)),int(e.get('approachOnly',False)),int(e.get('morris',False)),0,0)
    options=Options(parameters,flags,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,width,radius,normalization,len(grid),CSRTopology(a) if a is not None else None)
    result=apply(options,inputs,fields,grid)
    return _unused_gradients(result,(q,r,c,*(e.get(k) for k in ('queryGradRho','referenceGradRho','queryGradRhoL','referenceGradRhoL','queryField','referenceField','queryGravity','queryVelocities','referenceVelocities'))),used=(*inputs,*fields))
def _density(ctx,e):return _products(ctx,e,0)
def _velocity(ctx,e):return _products(ctx,e,1)
def _pressure(ctx,e):
    from ...pressure.native.nt_surface import _launch
    return _launch(ctx,e)


def native_spec(original,mode):
    functions=(_density,_velocity,_pressure)
    out=output() if mode==0 else output(lambda ctx,e:(ctx.domain.dim,))
    return replace(original,kernel=Kernel(original.kernel.key if original.kernel.key.startswith('frontend.native.') else 'frontend.native.'+original.kernel.key,functions[mode]),
                   tiledKernel=None,outputs=(out,),queryOnlyCRK=True)


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    functions = (_density, _velocity, _pressure)
    return native_spec(OperatorSpec(kernel=Kernel('frontend.native.delta.'+str(mode), functions[mode]),
        outputs=(), extras=extras, rowChunked=True), mode)
