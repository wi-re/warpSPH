"""Bounded native count/sum, distribution and mean reconstruction diagnostics."""
from dataclasses import replace
import torch
from warpSPHCore import CompactHashMap,SPHContext,OperationProperties,Corrections
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output,spec
from warpSPHCore.autograd import ExtraKind,RowRole,launchOperator
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference;c=ctx.corrections
    crk=c.crk[0] if isinstance(c.crk,tuple) else c.crk
    fields=[getattr(crk,'A',None),getattr(crk,'B',None),e.get('queryValues'),e.get('jacobian'),e.get('balsara')]
    # Neighbour counts are integer selected-branch controls. Geometry remains
    # live in all continuous consumers; distribution diagnostics retain their
    # forward-only contract.
    check_execution(*fields,allow_reverse=mode==0,allow_forward=mode==0);fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=mode==0,allow_forward=mode==0);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    params=[normalization,float(e.get('crit',0.)),float(e.get('fold',1.)),float(e.get('power',1.))]
    out=tuple(build().utility_rows(inputs,fields,params,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,mode,int(e.get('policy',0)),int(e.get('limiter',0)),int(e.get('rowStart',0))))
    return out if mode==2 else out[0]


def _sum(ctx,e):
    from .nt_sum import launch
    return launch(ctx,e)
def _distribution(ctx,e):return _launch(ctx,e,2)
def _phi(ctx,e):
    from .nt_phi_ad import Options,apply
    from warpSPHCore.native._topology import CSRTopology
    from ...adaptiveSupport.native.nt_support import _unused_gradients
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    geometry=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    adjacency=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    fields=[None,None,None,e['jacobian'],e['balsara']]
    check_execution(*fields,allow_reverse=True,allow_forward=True)
    inputs=[*geometry[:4],r.masses,q.kinds,r.kinds,*geometry[4:],adjacency.edgeOffsets,adjacency.numNeighbors,adjacency.paddedJ,None,None,None,None]
    options=Options((1.,e['crit'],e['fold'],e['power']),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,e['policy'],e['limiter'],e['rowStart'],CSRTopology(adjacency))
    result=apply(options,inputs,fields)
    return _unused_gradients(result,(q,r,getattr(q,'velocities',None),getattr(r,'velocities',None)),used=(*inputs,*fields))


def _sum_output(ctx,e):
    from .nt_sum import trailing
    return e['queryValues'].dtype,trailing(e['queryValues'])


def native_spec(original,mode=0):
    extras=tuple(replace(e,rowRole=RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    outputs=(output(dtype=torch.int32),) if mode==0 else ((replace(original.outputs[0],dtype=_sum_output),) if mode==1 else (output(),output()))
    return replace(original,kernel=Kernel(original.kernel.key if original.kernel.key.startswith('frontend.native.') else 'frontend.native.'+original.kernel.key,(_launch,_sum,_distribution)[mode]),tiledKernel=None,outputs=outputs,extras=extras,rowChunked=True,queryOnlyCRK=True)


def mean_phi(state,config,params,adjacency,jacobian,balsara):
    declaration=spec('frontend.native.mean_phi',_phi,(output(),),{'jacobian':RowRole.REFERENCE,'balsara':RowRole.REFERENCE,
        **{name:None for name in ('crit','fold','power','policy','limiter')},'rowStart':RowRole.ROW_START})
    ctx=SPHContext(state,OperationProperties(kernel=config.kernel),config.domain,adjacency,corrections=Corrections())
    return launchOperator(declaration,ctx,jacobian=jacobian,balsara=balsara,crit=float(params.reconstructionEtaCrit),fold=float(params.reconstructionEtaFold),power=float(params.reconstructionBalsaraPower),policy=int(params.velocityPairPolicy),limiter=int(params.limiterType),rowStart=0)


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    handler = (_launch, _sum, _distribution)[mode]
    return native_spec(OperatorSpec(kernel=Kernel('frontend.native.util.'+str(mode), handler),
        outputs=(output(),), extras=extras, rowChunked=True), mode)
