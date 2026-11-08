"""Maximum-support NaN selection through the affected frontend entrypoints."""
from dataclasses import replace
from importlib import import_module
import os
import pytest,torch
import warpSPHCore as sph
from test_nativePeriodicReplay import MODULES
from _liu_contract import close

OWNERS=('mdbc','vsig','rh_vmax','rh_entropy','delta_density','delta_viscosity',
        'dissipation_viscosity','conduction','heating','comp_heating',
        'surface_cover','surface_nearest','barecasco','owen_moments','omega')
BRANCHES=('right_nan','left_nan','both_nan','tie','right_nan_outside')


def fixture(owner,dim):
    if owner in ('owen_moments','omega'):
        from test_nativeSupportOperators import fixture as support_case
        from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
        from warpSPH.modules.adaptiveSupport.wp_omega import computeOmegaWarp
        q,r,d,a=support_case(dim)
        v=tuple(x.detach().clone().requires_grad_() for x in (q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,q.densities,r.densities,d.min,d.max))
        p=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.PartialSymmetric,operationMode=sph.OperationDirection.TrueAllToToAll)
        operation=computeOmegaWarp if owner=='omega' else computePsi0Warp
        def run(v,backend='native',properties=p):
            qi=replace(q,positions=v[0],supports=v[2],masses=v[4],densities=v[6])
            rj=replace(r,positions=v[1],supports=v[3],masses=v[5],densities=v[7])
            prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
            try:return operation(qi,properties,replace(d,min=v[8],max=v[9]),adjacency=a,referenceParticles=rj)
            finally:
                if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
                else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    else:
        data=import_module(MODULES[owner]).case(dim,**({'maximum':True} if owner=='rh_vmax' else {}))
        if owner=='mdbc':q,r,d,p,a,v,run=data
        else:ctx,v,states,run=data;d=ctx.domain;a=ctx.adjacency;p=ctx.properties
    return v,run,p,d,a


def outputs(y):return y if isinstance(y,tuple) else (y,)


def bars(y,v,weighted):
    live=[x for x in outputs(y) if x.requires_grad]
    seeds=[torch.linspace(.2,.9,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in live]
    if not live:return tuple(torch.zeros_like(x) for x in v)
    return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(v,torch.autograd.grad(live,v,seeds,allow_unused=True)))


@pytest.mark.parametrize('owner',OWNERS)
@pytest.mark.parametrize('branch',BRANCHES)
def test_maximum_support_entrypoint_products(owner,branch):
    # Rotate dimensions rather than multiplying every owner by the same axes.
    v,base,p,d,a=fixture(owner,1+OWNERS.index(owner)%3)
    with torch.no_grad():
        d.periodic.zero_();v[0].fill_(.2);v[1].fill_(.1);v[2].fill_(.8);v[3].fill_(.8)
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
        if branch in ('right_nan','both_nan','right_nan_outside'):v[3][1]=float('nan')
        if branch in ('left_nan','both_nan'):v[2][0]=float('nan')
        if branch=='right_nan_outside':v[0][0].fill_(1.5)
        if owner=='surface_nearest':v[19].zero_();v[20].zero_();v[20][1]=1
    p=replace(p,supportMode=sph.SupportScheme.PartialSymmetric)
    run=lambda values,backend='native':base(values,backend=backend,properties=p)
    for weighted in (False,True):
        y,z=run(v),run(v,'warp')
        for x,w in zip(outputs(y),outputs(z)):close(x,w)
        ga,gb=bars(y,v,weighted),bars(z,v,weighted)
        for k,(x,w) in enumerate(zip(ga,gb)):
            try:close(x,w)
            except AssertionError as error:raise AssertionError(f'role {k}: {error}') from error
        t=tuple(torch.nan_to_num(x.detach()).cos()*.001*(k+1) for k,x in enumerate(v))
        with torch.autograd.forward_ad.dual_level():
            dual=tuple(torch.autograd.forward_ad.make_dual(x,direction) for x,direction in zip(v,t))
            product=tuple(torch.autograd.forward_ad.unpack_dual(x) for x in outputs(run(dual)))
        # Warp has no JVP registration for these frontend entries. Where the
        # inherited reverse is finite, verify native forward/reverse duality.
        if all(torch.isfinite(x).all() for x in (*outputs(y),*ga)):
            seeds=[torch.linspace(.2,.9,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) if weighted else torch.ones_like(x) for x in outputs(y)]
            close(sum((tangent*seed).sum() for (_,tangent),seed in zip(product,seeds) if tangent is not None),sum((g*direction).sum() for g,direction in zip(ga,t)))


@pytest.mark.parametrize('owner',['delta_density','barecasco'])
def test_smooth_maximum_actual_reverse_forward_gradcheck(owner):
    v,run,p,d,a=fixture(owner,2)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    with torch.no_grad():v[2].fill_(.8);v[3].fill_(1.)
    p=replace(p,supportMode=sph.SupportScheme.PartialSymmetric)
    assert torch.autograd.gradcheck(lambda *x:run(x,properties=p),v,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('owner',['delta_density','barecasco'])
def test_maximum_support_capture_switches_selected_operand(owner,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    v,base,p,d,a=fixture(owner,2)
    with torch.no_grad():
        d.periodic.zero_();v[0].fill_(.2);v[1].fill_(.1);v[2].fill_(.8);v[3].fill_(.8);v[3][1]=float('nan')
        a.numNeighbors.zero_();a.numNeighbors[0]=1;a.paddedJ[0]=1
    p=replace(p,supportMode=sph.SupportScheme.PartialSymmetric)
    run=lambda values:base(values,properties=p)
    t=tuple(torch.nan_to_num(x.detach()).cos()*.001 for x in v)
    def evaluate():
        y=run(v);g=bars(y,v,True)
        with torch.autograd.forward_ad.dual_level():
            j=[torch.autograd.forward_ad.unpack_dual(x).tangent for x in outputs(run(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(v,t))))]
        return (*outputs(y),*g,*(x for x in j if x is not None))
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):evaluate()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=evaluate()
    with torch.no_grad():v[2][0]=float('nan');v[3][1]=.8
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,evaluate()):close(x,y)
    for x,y in zip(outputs(run(v)),outputs(base(v,backend='warp',properties=p))):close(x,y)
