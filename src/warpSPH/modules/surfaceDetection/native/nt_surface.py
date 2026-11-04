"""Surface detection with ordered strict winners and two-pass Barecasco physics."""
from dataclasses import replace
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraSpec,ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    fields=[getattr(crk,'A',None),getattr(crk,'B',None),e.get('coverAxes'),
        e.get('queryFreeSurfaceMask',e.get('freeSurfaceMask')),e.get('queryNormals',e.get('surfaceNormals')),
        e.get('referenceFreeSurfaceMask'),e.get('referenceNormals')]
    check_execution(*fields);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    scalar,vector=build().surface_rows(inputs,fields,normalization,float(e.get('halfAngle',e.get('barecascoThreshold',0.))),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('rowStart',0)))
    return vector if mode==0 else ((vector,scalar) if mode==3 else ((scalar,vector) if mode==5 else scalar))


def _cone(ctx,e):return _launch(ctx,e,1)
def _dilate(ctx,e):return _launch(ctx,e,2)
def _barecasco(ctx,e):return _launch(ctx,e,3)
def _maronne(ctx,e):return _launch(ctx,e,4)
def _nearest(ctx,e):return _launch(ctx,e,5)


def native_spec(original,mode=0):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name.startswith('query') or e.name in ('coverAxes','surfaceNormals') else RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    extras+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    scalar=output();vector=output(lambda ctx,e:(ctx.domain.dim,))
    outputs=(vector,) if mode==0 else ((vector,scalar) if mode==3 else ((scalar,vector) if mode==5 else (scalar,)))
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,(_launch,_cone,_dilate,_barecasco,_maronne,_nearest)[mode]),tiledKernel=None,
        outputs=outputs,extras=extras,rowChunked=True,queryOnlyCRK=True)
