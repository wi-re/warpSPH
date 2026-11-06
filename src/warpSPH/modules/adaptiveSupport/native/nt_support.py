"""Adaptive support on native CSR/grid traversal; Owen moments include AD."""
from dataclasses import replace
import torch
from warpSPHCore import CompactHashMap
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._row_dispatch import Kernel,output,spec
from warpSPHCore.autograd import RowRole,launchOperator
from ....native._build import build
from ....native._grid import borrow_grid


def _launch(ctx,e,mode):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    weighted=bool(e.get('weighted',False));tabulated=bool(e.get('tabulated',False))
    fields=[q.masses if weighted else None,q.densities if mode==0 or weighted else None,
        r.densities if weighted else None,e.get('queryIds'),e.get('referenceIds'),e.get('gradientCoefficients')]
    if mode==0:check_execution(*fields,r.masses)
    fields=[x.contiguous() if x is not None else None for x in fields]
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=mode==1,allow_forward=mode==1)
    grid,width,radius=borrow_grid(ctx.adjacency,allow_reverse=mode==1,allow_forward=mode==1)
    a=None if grid or (mode==1 and ctx.adjacency is None) else prepare_adjacency(q,r,ctx.domain,ctx.properties,ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    if mode==1:
        from .nt_support_ad import Options,moments
        options=Options(weighted,tabulated,float(e.get('gradientStep',1.)),normalization,
            ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,
            width,radius,len(grid))
        return moments(options,inputs,fields,grid)
    result=build().support_moments(inputs,fields,mode,weighted,tabulated,float(e.get('gradientStep',1.)),normalization,ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,grid,width,radius)
    return result[0] if mode==0 else tuple(result)


def _omega(ctx,e):return _launch(ctx,e,0)
def _psi(ctx,e):return _launch(ctx,e,1)


def native_spec(original,mode):
    return replace(original,kernel=Kernel('frontend.native.'+original.kernel.key,(_omega,_psi)[mode]),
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
