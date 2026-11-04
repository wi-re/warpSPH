"""Native fused ACSPH and nonlinear JST sensor with explicit owned field roles."""
from dataclasses import replace
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraKind,ExtraSpec,RowRole
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    fields=[q.densities,r.densities,e.get('queryPressures',e.get('pressures')),e.get('referencePressures',e.get('pressures')),volume,
        e.get('velocities'),e.get('viscosityVelocities'),e.get('fluidDiv'),e.get('masks')]
    check_execution(*fields);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    return tuple(build().ac_rows(inputs,fields,normalization,float(e.get('dynamicNu',0.)),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('pressureTerm',0)),bool(e.get('acoustic',False)),int(e.get('rowStart',0))))


def _fused(ctx,e):return _launch(ctx,e,1)


def native_spec(original,mode=0):
    def role(e):
        if mode==0:return RowRole.QUERY if e.name.startswith('query') else RowRole.REFERENCE
        if e.name in ('masks','fluidDiv'):return lambda ctx,x:RowRole.REPLICATED if x[e.name].shape[0]==1 else RowRole.REFERENCE
        return RowRole.REFERENCE
    extras=tuple(replace(e,rowRole=role(e)) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    if mode==1:extras+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,(_launch,_fused)[mode]),tiledKernel=None,
        outputs=(output(),output()) if mode==0 else (output(),*(output(lambda ctx,e:(ctx.domain.dim,)) for _ in range(3))),extras=extras,rowChunked=True,queryOnlyCRK=True)
