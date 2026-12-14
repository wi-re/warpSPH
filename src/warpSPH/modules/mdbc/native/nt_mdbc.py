"""Native boundary row maps sharing core CRK/radial evaluation."""
from dataclasses import replace
from types import SimpleNamespace
import torch
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections

    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    volume=c.volumes[1] if c.volumes[1] is not None else c.volumes[0]
    L=c.renorm
    if hasattr(L,'renormalizationMatrices'):L=L.renormalizationMatrices
    fields=[q.densities,r.densities,e['spacing'],volume,
        *(getattr(crk,k)[:len(q.supports)] if crk is not None else None for k in ('A','B','gradA','gradB')),L[:len(q.supports)] if L is not None else None,
        e.get('referenceQuantities'),e.get('queryVelocities'),e.get('referenceVelocities'),e.get('referenceOffsets')]
    check_execution(*fields,e.get('queryPositions'),allow_reverse=True,allow_forward=True)
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    from .nt_mdbc_ad import Options,apply
    from warpSPHCore.native._topology import CSRTopology
    options=Options(normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,CSRTopology(a))
    result=apply(options,inputs,fields)
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    return _unused_gradients(result,(q,r,c,e.get('queryOffsets')),used=(*inputs,*fields))


def native_spec(original):
    extras=tuple(replace(e,rowRole=RowRole.QUERY if e.name in ('queryPositions','queryVelocities','queryOffsets') else RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR and e.rowRole is None else e for e in original.extras)
    return replace(original,kernel=Kernel(original.kernel.key if original.kernel.key.startswith('frontend.native.') else 'frontend.native.'+original.kernel.key,_launch),tiledKernel=None,outputs=(output(lambda ctx,e:(ctx.domain.dim,)),output(lambda ctx,e:(ctx.domain.dim,),dtype=torch.int32)),extras=extras,rowChunked=True,queryOnlyCRK=True)


def declaration(extras):
    from warpSPHCore.autograd import OperatorSpec
    return native_spec(OperatorSpec(kernel=Kernel('frontend.native.mdbc.nopenshift', _launch),
        outputs=(), extras=extras))
