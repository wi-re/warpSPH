"""Native named 2D reference closures, residual, surface and shifting family."""
from dataclasses import replace
import torch
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraKind,ExtraSpec,RowRole,launchOperator as _operator
from ....native import backend
from ....native._build import build

_MODES={'_closures':0,'_moments':1,'_residual':2,'_kernel':3,'_surface_fields':4,'_surface_cone':5,'_surface_vicinity':6,
        '_surface_cone_source_arithmetic':7,'_moment_diagnostics':8}
_SHAPES=((0,2,2,0,2),(0,2,2,0),(0,2,2,2,2,2,0,0,0,0),(2,2,0,2,0,2,2,0),(0,2),(0,),(0,),(0,),(0,2,2,0,2,2,2,2))

def _launch(ctx,e,mode,compute_precision='source'):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    names=('velocities','pressures','lambdas','edges','normals','priorLambda','priorEdges','bodyForce','wallNormal','wallAverage','fluidDiv','velocityLap','pressureGrad','pressureLap','frozenSwitch','cellPositions','raw')
    fields=[q.densities,r.densities,q.masses,*[e.get(name) for name in names]]
    check_execution(*fields);fields=[f.to(dtype=q.positions.dtype).contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    origin=e.get('cellOrigin',(-.05,-.05))
    params=[normalization,float(e.get('dx',0.)),float(e.get('dt',0.)),
            float(e.get('pairMultiplicity',1.)),float(origin[0]),float(origin[1]),
            float(e.get('remapMultiplicity',e.get('pairMultiplicity',1.))),
            1.0000000116860974e-7 if q.positions.dtype==torch.float32 else 1e-15]
    flags=[int(e.get('nx',1024)),int(e.get('ny',512)),int(e['rowStart']),
           bool(e.get('cells',e.get('useSourceCells',e.get('sourceCells',False)))),
           bool(e.get('freezeSwitch',False)),mode,bool(e.get('stableDistance',False)),
           bool(e.get('normalizedAngles',False)),bool(e.get('projectionClamp',False)),
           bool(e.get('cohesionAngles',False)),bool(e.get('cohesionTerm',True)),
           bool(e.get('regularizationTerm',True)),bool(e.get('adjustedLimiter',False))]
    if mode==8:flags.append(bool(e.get('compensatedNormal',False)))
    if compute_precision=='float64':
        # Promote only after topology preparation: retain the original CSR,
        # row order and integer fields. No particle/domain object is mutated.
        def promote(t):
            return t.to(dtype=torch.float64) if t is not None and t.is_floating_point() else t
        inputs=[promote(t) for t in inputs]
        fields=[promote(t) for t in fields]
    result=tuple(build().ac_reference_rows(inputs,fields,params,list(map(int,flags)),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value))
    if compute_precision=='float64':
        result=tuple(t.to(dtype=q.positions.dtype) for t in result)
    return result[0] if len(result)==1 else result


def launch_operator(original,ctx,*,compute_precision='source',**extras):
    if compute_precision not in ('source','float64'):
        raise ValueError('Unknown native stage compute precision')
    if compute_precision!='source' and backend()!='native':
        raise ValueError('Stage precision ablation requires native operators')
    if backend()!='native':return _operator(original,ctx,**extras)
    mode=_MODES[original.kernel.key]
    fields=tuple(replace(e,rowRole=RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    fields+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    declaration=replace(original,kernel=Kernel('frontend.native.reference.'+original.kernel.key+'.'+compute_precision,lambda c,e:_launch(c,e,mode,compute_precision)),tiledKernel=None,
        outputs=tuple(output((2,) if d else ()) for d in _SHAPES[mode]),extras=fields,rowChunked=True,queryOnlyCRK=True)
    return _operator(declaration,ctx,**extras,rowStart=0)
