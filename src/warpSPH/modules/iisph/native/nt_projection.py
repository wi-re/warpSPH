"""Native IISPH linear pressure maps with explicit global-field roles."""
from dataclasses import replace
from warpSPHCore import CompactHashMap
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from warpSPHCore.autograd import ExtraSpec,ExtraKind,RowRole
from ....native._build import build


def _launch(ctx,e,mode=0):
    if mode==0:
        from .nt_gradient_sum import launch
        return launch(ctx,e)
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    names=('restVolumes','densityRatio','gradientSum','wallGradient','contactPressure','normalizedPressure','contactPoints','denominator','field','gravity')
    fields=[e.get(name) for name in names];check_execution(*fields)
    fields=[f.contiguous() if f is not None else None for f in fields]
    g=prepare_geometry(q,r,ctx.domain);a=prepare_adjacency(q,r,ctx.domain,ctx.properties,None if isinstance(ctx.adjacency,CompactHashMap) else ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets,a.numNeighbors,a.paddedJ,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    return build().projection_rows(inputs,fields,normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,mode,int(e.get('rowStart',0)))


def _wall(ctx,e):
    from .nt_wall_gradient import launch
    return launch(ctx,e)
def _rate(ctx,e):
    from .nt_density_rate import launch
    return launch(ctx,e)
def _force(ctx,e):
    from .nt_pressure_acceleration import launch
    return launch(ctx,e)
def _diagonal(ctx,e):
    from .nt_pressure_diagonal import launch
    return launch(ctx,e)
def _contact(ctx,e):
    from .nt_contact_diagonal import launch
    return launch(ctx,e)
def _gravity(ctx,e):
    from .nt_sampled_gravity import launch
    return launch(ctx,e)


def native_spec(original,mode=0):
    extras=tuple(replace(e,rowRole=RowRole.REFERENCE) if e.kind is ExtraKind.TENSOR else e for e in original.extras)
    if not any(e.name=='rowStart' for e in extras):extras+=(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START),)
    return replace(original,kernel=Kernel(original.kernel.key if original.kernel.key.startswith('frontend.native.') else 'frontend.native.'+original.kernel.key,(_launch,_wall,_rate,_force,_diagonal,_contact,_gravity)[mode]),tiledKernel=None,
        outputs=(output(lambda ctx,e:(ctx.domain.dim,)) if mode in (0,1,3,6) else output(),),extras=extras,rowChunked=True,queryOnlyCRK=True)


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    handler = (_launch, _wall, _rate, _force, _diagonal, _contact, _gravity)[mode]
    return native_spec(OperatorSpec(kernel=Kernel('frontend.native.projection.'+str(mode), handler),
        outputs=(), extras=extras, rowChunked=True), mode)
