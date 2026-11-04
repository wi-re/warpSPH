"""Native raw/sample shifts, characteristic velocity and implicit pair terms."""
from dataclasses import replace
from ctypes import c_float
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


def _raw(ctx,e):return _launch(ctx,e,0)
def _sample(ctx,e):return _launch(ctx,e,1)
def _velocity(ctx,e):return _launch(ctx,e,2)


def native_spec(original,mode):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name=='queryVelocities' else RowRole.REFERENCE)
        if e.name in ('queryVelocities','referenceVelocities') else e for e in original.extras)
    extras+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,(_raw,_sample,_velocity)[mode]),
        tiledKernel=None,outputs=(output() if mode==2 else output(lambda ctx,e:(ctx.domain.dim,)),),
        extras=extras,rowChunked=True,queryOnlyCRK=True)


def pairs(state,domain,kernel,adjacency):
    ids=adjacency.livePairs(backend='native')
    fields=[state.positions,state.supports,domain.min,domain.max,domain.periodic,*ids]
    check_execution(*fields)
    return tuple(build().shifting_pairs([f.contiguous() for f in fields],kernel.value))
