"""Native pressure-volume sums and conservative per-side force/work."""
from dataclasses import replace
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    names=('queryVelocities','referenceVelocities','queryWeights','referenceWeights','queryFactors','referenceFactors','queryGradH','referenceGradH')
    fields=[q.masses,*[e.get(name) for name in names]]
    if mode==0:fields[4]=e['weights']
    check_execution(*fields);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    return tuple(build().pesph_rows(inputs,fields,normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('rowStart',0))))


def _force(ctx,e):return _launch(ctx,e,1)


def native_spec(original,mode=0):
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,(_launch,_force)[mode]),tiledKernel=None,
        outputs=tuple(output() for _ in range(5)) if mode==0 else (output(lambda ctx,e:(ctx.domain.dim,)),output()),rowChunked=True,queryOnlyCRK=True)
