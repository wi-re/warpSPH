"""Native corrected delta diffusion/pressure adapters on core owned-row dispatch."""
from dataclasses import replace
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


def _density(ctx,e):return _launch(ctx,e,0)
def _velocity(ctx,e):return _launch(ctx,e,1)
def _pressure(ctx,e):return _launch(ctx,e,2)


def native_spec(original,mode):
    functions=(_density,_velocity,_pressure)
    out=output() if mode==0 else output(lambda ctx,e:(ctx.domain.dim,))
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,functions[mode]),
                   tiledKernel=None,outputs=(out,),queryOnlyCRK=True)
