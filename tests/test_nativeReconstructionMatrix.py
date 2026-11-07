"""Frontend gradient moment reuses the qualified native covariance equation."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from _sum_contract import case as sum_case
from _liu_contract import oracle,close
from warpSPH.modules.shockCapturing.wp_computeM import computeMWarp


def case(dimension=2,kernel=None,correction=True,volume=True):
    q,r,d,p,g,v,states,_=sum_case(dimension,kernel=kernel);p=replace(p,supportMode=sph.SupportScheme.Scatter)
    eye=torch.eye(dimension,device=v[0].device,dtype=v[0].dtype).repeat(3,1,1)*1.1
    v=(*v,eye.requires_grad_(),torch.ones_like(v[2]).requires_grad_(),torch.ones_like(v[3]).requires_grad_())
    def run(values,backend='native',adjacency=g,properties=p):
        qi,rj,domain=states(values)
        prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
        try:return computeMWarp(qi,properties,domain,queryVolumes=None,referenceVolumes=values[15] if volume else None,adjacency=adjacency,referenceParticles=rj,crkState=sph.CRKState(*values[10:14]) if correction else None,renormalizationState=values[17] if correction else None,gradHState=sph.GradHState(values[18],values[19]))
        finally:
            if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
            else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    return q,r,d,p,g,v,run


def compare(v,run,properties=None):
    kwargs={} if properties is None else {'properties':properties}
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs);close(a,b)
        seed=torch.linspace(-.3,.7,a.numel(),device=a.device,dtype=a.dtype).reshape_as(a) if weighted else torch.ones_like(a)
        ga=torch.autograd.grad(a,v,seed,allow_unused=True);gb=torch.autograd.grad(b,v,seed,allow_unused=True)
        for x,y,z in zip(ga,gb,v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)
        direction=tuple(x.detach().sin()*.01 for x in v)
        with torch.autograd.forward_ad.dual_level():
            tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)),**kwargs)).tangent
        close((tangent*seed).sum(),sum((x*t).sum() for x,t in zip(ga,direction) if x is not None))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_frontend_scalar_weighted_reverse_and_jvp(kernel):
    i=list(sph.KernelFunctions).index(kernel);q,r,d,p,g,v,run=case(1+i%3,kernel)
    compare(v,run,replace(p,supportMode=list(sph.SupportScheme)[i%len(sph.SupportScheme)]))


@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
@pytest.mark.parametrize('volume',[False,True])
def test_independent_equation_and_actual_gradcheck(dimension,correction,volume):
    q,r,d,p,g,v,run=case(dimension,correction=correction,volume=volume)
    y=run(v);expected=-oracle(v,d,correction,volume)[2][:,1:,1:];close(y,expected)
    seed=y.detach().cos();ga=torch.autograd.grad(y,v,seed,allow_unused=True);gb=torch.autograd.grad(expected,v,seed,allow_unused=True)
    for x,z,w in zip(ga,gb,v):close(torch.zeros_like(w) if x is None else x,torch.zeros_like(w) if z is None else z)
    if y.dtype==torch.float64:assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('correction',[False,True])
def test_support_policies_and_corrections(support,correction):
    q,r,d,p,g,v,run=case(correction=correction);compare(v,run,replace(p,supportMode=support))


@pytest.mark.parametrize('direction',[sph.OperationDirection.FluidToFluid,sph.OperationDirection.BoundaryToFluid,sph.OperationDirection.TrueAllToToAll])
@pytest.mark.parametrize('calibration',[False,True])
def test_masks_calibration_and_ignored_omega(direction,calibration):
    q,r,d,p,g,v,run=case();compare(v,run,replace(p,operationMode=direction,calibrateNormalization=calibration,n_h=1.8))


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_reverse_and_mutation(widths):
    q,r,d,p,g,v,run=case();g.paddedJ=g.paddedJ.to(widths[0]);g.edgeOffsets=g.edgeOffsets.to(widths[1]);g.numNeighbors[1]=0;g.paddedJ[1]=g.paddedJ[0]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);prior=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);values=[]
        for _ in range(3):
            y=run(v);values.append(torch.autograd.grad(y,v,torch.ones_like(y),allow_unused=True))
        for x,y in zip(values[0],values[-1]):
            if x is not None:torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(prior)
    y=run(v);bars=torch.autograd.grad(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype),allow_unused=True)
    assert all(x is None or not x.count_nonzero() for x in bars)
    y=run(v);g.paddedJ[0]=2
    with pytest.raises(RuntimeError,match='modified by an inplace|topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dimension',[1,2,3])
def test_corrected_velocity_and_state_gradient_composition(dimension,monkeypatch):
    from types import SimpleNamespace
    from test_nativeCRKOperators import fixture
    from warpSPH.modules.reconstruction.gradient import computeVelocityJacobian,computeStateGradients
    ctx,e=fixture(dimension,sph.get_torch_precision(),equal=True);q=ctx.query
    v=tuple(x.detach().requires_grad_() for x in (q.positions,q.supports,q.masses,q.densities,e['queryVelocities'],e['queryPressures']))
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain,supportMode=sph.SupportScheme.Scatter)
    def run(backend):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        state=replace(q,positions=v[0],supports=v[1],masses=v[2],densities=v[3]);state.velocities=v[4];state.pressures=v[5]
        # Core gradient remains the qualified native route in both controls;
        # isolate the newly routed frontend moment before the shared spectral AD.
        return computeVelocityJacobian(state,cfg,adjacency=ctx.adjacency),computeStateGradients(state,cfg,adjacency=ctx.adjacency)
    a=run('native');b=run('warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(x.detach().cos() for x in a);ga=torch.autograd.grad(a,v,seed);gb=torch.autograd.grad(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)


@pytest.mark.parametrize('dimension',[1,2,3])
def test_capture_primal_reverse_and_jvp(dimension,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    *_,v,run=case(dimension);direction=tuple(x.detach().cos()*.01 for x in v)
    def outputs():
        y=run(v);bars=torch.autograd.grad(y,v,torch.ones_like(y),allow_unused=True)
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))).tangent
        return y,*[torch.zeros_like(x) if b is None else b for x,b in zip(v,bars)],tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[10].add_(.03);v[15].mul_(1.01)
    graph.replay();torch.cuda.synchronize();expected=outputs()
    for x,y in zip(captured,expected):close(x,y)
