"""Adaptive support on native CSR/grid traversal with first-order products."""
from dataclasses import replace,is_dataclass,fields as data_fields
import torch
from warpSPHCore import CompactHashMap
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output,spec
from warpSPHCore.autograd import RowRole,launchOperator,OperatorSpec
from ....native._build import build
from ....native._grid import borrow_grid


def _tensors(value):
    if isinstance(value,torch.Tensor):yield value
    elif isinstance(value,(tuple,list)):
        for item in value:yield from _tensors(item)
    elif is_dataclass(value):
        for field in data_fields(value):yield from _tensors(getattr(value,field.name))


def _unused_gradients(result,ignored,*,used=()):
    # Warp's struct wrapper returns zero gradients even for unused floating
    # fields. Preserve that API without reading their values (0*NaN is unsafe).
    seen={id(t) for t in used if t is not None};outputs=result if isinstance(result,tuple) else (result,)
    transformed=torch._C._are_functorch_transforms_active()
    for tensor in _tensors(ignored):
        if id(tensor) in seen or not tensor.is_floating_point():continue
        seen.add(id(tensor))
        active=transformed or (torch.is_grad_enabled() and tensor.requires_grad) or torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
        if not active:continue
        term=tensor.unsqueeze(0)[:0].sum().to(device=outputs[0].device,dtype=outputs[0].dtype)
        # Expand the zero view before adding: Torch's scalar batched/unbatched
        # broadcasting can attempt select(0) when the vmap batch is empty.
        outputs=tuple(value+term.to(device=value.device,dtype=value.dtype).expand_as(value) for value in outputs)
    return outputs if isinstance(result,tuple) else outputs[0]


def _launch(ctx,e,mode):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    weighted=bool(e.get('weighted',False));tabulated=bool(e.get('tabulated',False))
    fields=[q.masses if weighted else None,q.densities if mode==0 or weighted else None,
        r.densities if weighted else None,e.get('queryIds'),e.get('referenceIds'),e.get('gradientCoefficients')]
    fields=[x.contiguous() if x is not None else None for x in fields]
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=True,allow_forward=True)
    grid,width,radius=borrow_grid(ctx.adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid or ctx.adjacency is None else prepare_adjacency(q,r,ctx.domain,ctx.properties,ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    from .nt_support_ad import Options,moments,omega
    options=Options(weighted,tabulated,float(e.get('gradientStep',1.)),normalization,
        ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,
        width,radius,len(grid),mode)
    result=(omega if mode==0 else moments)(options,inputs,fields,grid)
    ignored=(q.masses if not weighted else None,
             r.masses if mode==1 and not weighted else None,
             q.densities if mode==1 and not weighted else None,
             r.densities if not weighted else None,
             e.get('gradientCoefficients') if not tabulated else None,ctx.corrections)
    return _unused_gradients(result,ignored)


def _omega(ctx,e):return _launch(ctx,e,0)
def _psi(ctx,e):return _launch(ctx,e,1)


def declaration(mode):
    """Native metadata for the two shared support-moment entry points."""
    key = ('computeOmega_Kernel', 'computePsi0_Kernel')[mode]
    return OperatorSpec(kernel=Kernel('frontend.native.' + key, (_omega, _psi)[mode]),
        outputs=(output(),) if mode == 0 else (output(), output()),
        rowChunked=True, queryOnlyCRK=True)


def native_spec(original,mode):
    key = original.kernel.key
    if not isinstance(original.kernel, Kernel):
        key = 'frontend.native.' + key
    return replace(original,kernel=Kernel(key,(_omega,_psi)[mode]),
        tiledKernel=None,outputs=(output(),) if mode==0 else (output(),output()),queryOnlyCRK=True)


def material(ctx,ids,weighted,gradient,step,tabulated):
    declaration=spec('frontend.native.support.material',_psi,(output(),output()),dict(
        queryIds=RowRole.QUERY,referenceIds=RowRole.REFERENCE,weighted=None,tabulated=None,
        gradientCoefficients=RowRole.REPLICATED,gradientStep=None))
    return launchOperator(declaration,ctx,queryIds=ids,referenceIds=ids,weighted=weighted,tabulated=tabulated,gradientCoefficients=gradient,gradientStep=step)


def samples(kernel,dimension,n,device,dtype,mode=0,minimum=0.,maximum=1.):
    return tuple(build().support_samples(torch.empty(0,device=device,dtype=dtype),n,dimension,mode,kernel.value,minimum,maximum))


def lattice(kernel,minimum,maximum,n,table):
    from warpSPHCore import get_torch_precision
    device=torch.device('cuda',torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')
    columns=[samples(kernel,D,n,device,get_torch_precision(),1,minimum,maximum) for D in (1,2,3)]
    return columns[-1][0].clone(),*(torch.stack([c[k] for c in columns],1).double() for k in (1,4 if table=='lattice' else 2,3))
