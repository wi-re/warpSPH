"""Godunov and Inutsuka pair physics with shared native Riemann states."""
from dataclasses import replace
from warpSPHCore import CompactHashMap,AdjacencyList
from warpSPHCore.native._checks import check_execution
from warpSPHCore.native._inputs import prepare_geometry,prepare_adjacency
from warpSPHCore.native._row_dispatch import Kernel,output
from ....native._build import build


def _launch(ctx,e,mode=0):
    q=ctx.query;r=q if ctx.reference is None else ctx.reference
    p=e.get('params');order=int(e.get('order',1));reconstruct=mode==2 or bool(p and p.riemannReconstruction)
    names=('queryVelocities','referenceVelocities','queryPressures','referencePressures','queryVelocityTensor','referenceVelocityTensor','queryStateGradients','referenceStateGradients','queryAccelerations')
    fields=[q.densities,r.densities,*[e.get(name) for name in names],e.get('queryH',e.get('queryGaussianH')),e.get('referenceH',e.get('referenceGaussianH')),e.get('queryGradRho'),e.get('referenceGradRho')]
    check_execution(*fields,allow_reverse=mode in (0,1,2),allow_forward=mode in (0,1,2))
    g=prepare_geometry(q,r,ctx.domain,allow_reverse=mode in (0,1,2),allow_forward=mode in (0,1,2))
    from ....native._grid import borrow_grid
    grid,width,radius=borrow_grid(ctx.adjacency,allow_reverse=mode in (0,1,2),allow_forward=mode in (0,1,2)) if mode in (0,1,2) else ([],0.,0)
    if mode in (0,1,2) and ctx.adjacency is None:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        import torch
        with torch.no_grad():
            adjacency=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),ctx.domain.periodic,ctx.domain,mode=ctx.properties.supportMode)
        grid,width,radius=borrow_grid(adjacency,allow_reverse=True,allow_forward=True)
    a=None if grid else prepare_adjacency(q,r,ctx.domain,ctx.properties,ctx.adjacency)
    inputs=[*g[:4],r.masses,q.kinds,r.kinds,*g[4:],a.edgeOffsets if a is not None else None,a.numNeighbors if a is not None else None,a.paddedJ if a is not None else None,None,None,None,None]
    normalization=1.
    if ctx.properties.calibrateNormalization:
        from warpSPHCore.util.latticeDensity import latticeDensityFactor
        normalization=latticeDensityFactor(ctx.properties.kernel,float(ctx.properties.n_h),ctx.domain.dim)
    params=[float(e.get('gamma',5/3)),normalization,float(e.get('widthFactor',1.)),float(e.get('halfDt',0.)),float(p.reconstructionEtaCrit) if p else 0.,float(p.reconstructionEtaFold) if p else 1.,float(p.shockSwitchC) if p else 0.]
    flags=[mode,order,p.stateLimiter if p else 0,p.limiterType if p else 0,p.riemannSolver if p else 0,reconstruct,bool(p and p.cubicVolume and e.get('cubic',True)),bool(p and p.interfaceClamp),bool(p and p.timeCentredEnergy)]
    if mode in (0,1,2):
        if mode==0:
            from .nt_gauss_density_ad import Options,apply
            check_execution(r.masses,allow_reverse=True,allow_forward=True)
        elif mode==1:
            from .nt_gsph_ad import Options,apply
        else:
            from .nt_inutsuka_ad import Options,apply
        from warpSPHCore.native._topology import CSRTopology
        from ...adaptiveSupport.native.nt_support import _unused_gradients
        options=Options(tuple(params),tuple(map(int,flags)),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e.get('rowStart',0)),width,radius,len(grid),CSRTopology(a) if isinstance(a,AdjacencyList) else None)
        result=apply(options,inputs,fields,grid)
        return _unused_gradients(result,(q,r,ctx.corrections),used=(*inputs,*fields))
    return tuple(build().godunov_rows(inputs,fields,params,list(map(int,flags)),ctx.properties.kernel.value,ctx.properties.supportMode.value,ctx.properties.operationMode.value,int(e.get('rowStart',0))))


def _gsph(ctx,e):return _launch(ctx,e,1)
def _inutsuka(ctx,e):return _launch(ctx,e,2)


def native_spec(original,mode=0):
    key = original.kernel.key if isinstance(original.kernel,Kernel) else 'frontend.native.'+original.kernel.key
    return replace(original,kernel=Kernel(key,(_launch,_gsph,_inutsuka)[mode]),tiledKernel=None,
        outputs=(output(lambda ctx,e:(ctx.domain.dim,)),output()),rowChunked=True,queryOnlyCRK=True)


def declaration(mode, extras):
    from warpSPHCore.autograd import OperatorSpec
    name = ('gaussianDensity_Kernel', 'computeGodunov_Kernel', 'computeInutsuka_Kernel')[mode]
    return OperatorSpec(kernel=Kernel('frontend.native.' + name, (_launch, _gsph, _inutsuka)[mode]),
        outputs=(output(lambda ctx, e: (ctx.domain.dim,)), output()),
        extras=extras, rowChunked=True, queryOnlyCRK=True)
