"""Native projection alpha and sampled wall moment on explicit CSR/owned rows."""
from dataclasses import replace
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e,mode=0):
    if mode==0:
        from .nt_alpha import launch
        return launch(ctx,e)
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    if mode==0 and (ctx.adjacency is None or isinstance(ctx.adjacency,CompactHashMap)):
        raise NotImplementedError('Native alpha requires explicit CSR/owned rows; the legacy per-cell squared-sum grid policy is not qualified')
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    fields=[q.masses if mode==0 else None,r.densities if mode==1 else None,volume if mode==1 else None,
        *(getattr(crk,k) if crk is not None and (mode==0 or k in ('A','B')) else None for k in ('A','B','gradA','gradB')),L if mode==0 else None,
        e.get('queryApparentAreas'),e.get('referenceApparentAreas')]
    check_execution(*fields);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    return build().incompressible_moments(inputs,fields,normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode)


def _wall(ctx,e):
    from .nt_wall import launch
    return launch(ctx,e)


def native_spec(original,mode=0):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name.startswith('query') else RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,(_launch,_wall)[mode]),tiledKernel=None,
        outputs=(output() if mode==0 else output(lambda ctx,e:(ctx.domain.dim,)),),extras=extras,rowChunked=True,queryOnlyCRK=True)
