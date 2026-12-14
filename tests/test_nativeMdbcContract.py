"""MDBC fixed-topology primal, backward/VJP and native first-order JVP."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from _mdbc_contract import case,oracle,close,SPACING


def compare(v,run,p=None):
    kwargs={} if p is None else {'properties':p}
    for weighted in (False,True):
        a=run(v,**kwargs);b=run(v,backend='warp',**kwargs)
        close(a[0],b[0]);torch.testing.assert_close(a[1],b[1],rtol=0,atol=0);assert not a[1].requires_grad
        seed=torch.linspace(.1,.7,a[0].numel(),device=a[0].device,dtype=a[0].dtype).reshape_as(a[0]) if weighted else torch.ones_like(a[0])
        ga=torch.autograd.grad(a[0],v,seed,allow_unused=True);gb=torch.autograd.grad(b[0],v,seed,allow_unused=True)
        for x,y,z in zip(ga,gb,v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)
        direction=tuple(x.detach().cos()*.01 for x in v)
        with torch.autograd.forward_ad.dual_level():
            dual=tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction));tangent=torch.autograd.forward_ad.unpack_dual(run(dual,**kwargs)[0]).tangent
        if all(x is None or x.isfinite().all() for x in ga):
            close((tangent*seed).sum(),sum((x*t).sum() for x,t in zip(ga,direction) if x is not None))
        else:
            # Warp has no JVP for its nonfinite zero-seed replay. Native's
            # extension differentiates the inactive piecewise map as zero.
            assert not a[1].count_nonzero() and not tangent.count_nonzero()


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_gate_primal_scalar_weighted_reverse_and_jvp(kernel):
    index=list(sph.KernelFunctions).index(kernel);*_,p,g,v,run=case(1+index%3,kernel)
    compare(v,run,replace(p,supportMode=list(sph.SupportScheme)[index%len(sph.SupportScheme)]))


@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
def test_independent_reflection_equation_and_actual_gradcheck(dimension,correction):
    q,r,d,p,g,v,run=case(dimension,correction=correction);a=run(v);b=oracle(v,d)
    assert a[1].count_nonzero()
    close(a[0],b[0]);torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)
    seed=a[0].detach().cos();ga=torch.autograd.grad(a[0],v,seed,allow_unused=True);gb=torch.autograd.grad(b[0],v,seed,allow_unused=True)
    for x,y,z in zip(ga,gb,v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)
    if v[0].dtype==torch.float64:assert torch.autograd.gradcheck(lambda *x:run(x)[0],v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('direction',[sph.OperationDirection.AllToAll,sph.OperationDirection.FluidToBoundary,sph.OperationDirection.BoundaryToFluid])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_direction_support_and_calibration(direction,support):
    q,r,d,p,g,v,run=case();compare(v,run,replace(p,operationMode=direction,supportMode=support,calibrateNormalization=True,n_h=1.8))


@pytest.mark.parametrize('state',['penetrated','ramp','grazing','opening','zero_offset','negative_kernel','nan_kernel','outside','zero_mass'])
def test_contact_boundaries_and_zero_gate_derivatives(state):
    q,r,d,p,g,v,run=case(correction=True);v=list(v)
    if state=='penetrated':v[0]=v[0]-.3
    elif state=='ramp':v[0]=v[0]+.01
    elif state=='grazing':v[18]=torch.zeros_like(v[18]);v[19]=torch.zeros_like(v[19])
    elif state=='opening':v[18]=-v[18]
    elif state=='zero_offset':v[20]=torch.zeros_like(v[20])
    elif state=='negative_kernel':v[10]=-v[10]
    elif state=='nan_kernel':v[10]=torch.full_like(v[10],float('nan'))
    elif state=='outside':v[3]=torch.full_like(v[3],.001);v[2]=torch.full_like(v[2],.001)
    elif state=='zero_mass':v[4]=torch.zeros_like(v[4])
    v=tuple(x.detach().requires_grad_() for x in v);compare(v,run)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_determinism_zero_and_metadata_guards(widths):
    q,r,d,p,g,v,run=case();g.paddedJ=g.paddedJ.to(widths[0]);g.edgeOffsets=g.edgeOffsets.to(widths[1]);g.numNeighbors[1]=0;g.paddedJ[1]=g.paddedJ[0]
    def strided(x):
        t=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);t[...,0]=x.detach();return t[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);prior=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);results=[]
        for _ in range(3):
            y=run(v);results.append(torch.autograd.grad(y[0],v,torch.ones_like(y[0]),allow_unused=True))
        for x,y in zip(results[0],results[-1]):
            if x is not None:torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(prior)
    y=run(v);bars=torch.autograd.grad(y[0],v,torch._efficientzerotensor(y[0].shape,device=y[0].device,dtype=y[0].dtype),allow_unused=True)
    assert all(x is None or not x.count_nonzero() for x in bars)
    y=run(v);g.paddedJ=g.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)
    y=run(v)
    with torch.no_grad():v[20][0,0]+=.01
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)


def test_search_inference_empty_and_first_order_scope():
    q,r,d,p,g,v,run=case();a=run(v);b=run(v,adjacency=None)
    for x,y in zip(a,b):close(x,y)
    with torch.inference_mode():
        frozen=tuple(x.detach().clone() for x in v)
        for x,y in zip(run(frozen),a):close(x,y)
    g.numNeighbors.zero_();y=run(v);assert not y[0].count_nonzero() and not y[1].count_nonzero()
    with torch.autograd.forward_ad.dual_level():
        tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,torch.ones_like(x)) for x in v))[0]).tangent
    with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(tangent.sum(),v,allow_unused=True)
    with torch.autograd.forward_ad.dual_level():
        with pytest.raises(NotImplementedError,match='JVPSpec'):run(tuple(torch.autograd.forward_ad.make_dual(x,torch.ones_like(x)) for x in v),backend='warp')


@pytest.mark.parametrize('dimension',[1,2,3])
def test_capture_primal_reverse_and_jvp(dimension,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    *_,v,run=case(dimension);direction=tuple(x.detach().cos()*.01 for x in v)
    def outputs():
        y=run(v);bars=torch.autograd.grad(y[0],v,torch.ones_like(y[0]),allow_unused=True)
        with torch.autograd.forward_ad.dual_level():
            tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))[0]).tangent
        return *y,*[torch.zeros_like(x) if b is None else b for x,b in zip(v,bars)],tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[18].sub_(.01);v[20].mul_(1.01)
    graph.replay();torch.cuda.synchronize();expected=outputs()
    for x,y in zip(captured,expected):close(x,y)


def test_shared_particle_velocity_and_offset_roles(monkeypatch):
    from test_nativeCRKOperators import fixture
    from warpSPH.modules.mdbc.wp_nopenshift import computeMdbcNoPenShiftWarp
    ctx,e=fixture(2,sph.get_torch_precision(),equal=True);q=ctx.query
    x=q.positions.detach().requires_grad_();velocity=e['queryVelocities'].detach().requires_grad_();offset=((q.positions-.5)*.1).detach().requires_grad_()
    def run(backend):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        return computeMdbcNoPenShiftWarp(replace(q,positions=x),replace(ctx.properties,operationMode=sph.OperationDirection.TrueAllToToAll),ctx.domain,spacing=0.5,queryVelocities=velocity,queryOffsets=offset,adjacency=ctx.adjacency)
    a=run('native');b=run('warp');close(a[0],b[0]);seed=torch.ones_like(a[0])
    ga=torch.autograd.grad(a[0],(x,velocity,offset),seed);gb=torch.autograd.grad(b[0],(x,velocity,offset),seed)
    for y,z in zip(ga,gb):close(y,z)


@pytest.mark.parametrize('populations',[(0,4),(3,0),(0,0)])
def test_empty_population_and_zero_reverse(populations,monkeypatch):
    from warpSPH.modules.mdbc.wp_nopenshift import computeMdbcNoPenShiftWarp
    q,r,d,p,g,v,run=case();n,m=populations
    q=replace(q,positions=v[0][:n],supports=v[2][:n],masses=v[4][:n],densities=v[6][:n],kinds=q.kinds[:n])
    r=replace(r,positions=v[1][:m],supports=v[3][:m],masses=v[5][:m],densities=v[7][:m],kinds=r.kinds[:m])
    graph=sph.AdjacencyList(None,torch.empty(0,device=v[0].device,dtype=torch.int64),torch.zeros(n,device=v[0].device,dtype=torch.int32),torch.zeros(n,device=v[0].device,dtype=torch.int64),n,m)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    y=computeMdbcNoPenShiftWarp(q,p,d,spacing=SPACING,queryVelocities=v[18][:n],referenceVelocities=v[19][:m],queryOffsets=v[21][:n],referenceOffsets=v[20][:m],adjacency=graph,referenceParticles=r)
    assert y[0].shape==(n,d.dim) and not y[0].count_nonzero() and not y[1].count_nonzero()
    assert all(x is None or not x.count_nonzero() for x in torch.autograd.grad(y[0].sum(),v,allow_unused=True))


def test_exact_lower_contact_clamp_tie():
    q,r,d,p,g,v,run=case(1,correction=False);v=list(v);d.periodic.zero_()
    offset=v[20].new_full(v[20].shape,-.25);length=offset[0,0].abs()+1e-12;normal=-offset[0,0]/length
    delta=.25*(length+1e-12)/normal
    v[0]=torch.full_like(v[0],float(delta));v[1]=torch.zeros_like(v[1]);v[20]=offset
    v=tuple(x.detach().requires_grad_() for x in v)
    ratio=(v[0][0,0]*normal)/(length+1e-12)
    assert ratio==.25
    compare(v,run)


def test_public_post_step_impulse_composition(monkeypatch):
    from types import SimpleNamespace
    from test_nativeCRKOperators import fixture
    from warpSPH.modules.mdbc.corrections import applyNoPenetration,noPenShift
    ctx,e=fixture(2,sph.get_torch_precision(),equal=True);q=ctx.query;q.kinds[4:]=1
    x=q.positions.detach().requires_grad_();velocity=e['queryVelocities'].detach().requires_grad_();offset=((q.positions-.5)*.1).detach().requires_grad_()
    def run(backend):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        state=SimpleNamespace(**vars(replace(q,positions=x)),velocities=velocity,ghostOffsets=offset)
        config=SimpleNamespace(dx=0.5,kernel=ctx.properties.kernel,domain=ctx.domain,_hasBoundaryParticles=True)
        scheme=SimpleNamespace(mdbcNoPenShiftMode='impulse')
        system=SimpleNamespace(state=state,adjacency=ctx.adjacency)
        system._noPenShift=lambda c,s:noPenShift(system,c,s)
        diagnostic=applyNoPenetration(system,None,.01,config,scheme)
        assert diagnostic[0].count_nonzero()
        return system.state.velocities
    a=run('native');b=run('warp');close(a,b);seed=a.detach().cos()
    ga=torch.autograd.grad(a,(x,velocity,offset),seed);gb=torch.autograd.grad(b,(x,velocity,offset),seed)
    for y,z in zip(ga,gb):close(y,z)


def test_native_unused_density_can_be_absent(monkeypatch):
    from test_nativeCRKOperators import fixture
    from warpSPH.modules.mdbc.wp_nopenshift import computeMdbcNoPenShiftWarp
    ctx,e=fixture(2,sph.get_torch_precision(),equal=True);q=ctx.query
    velocity=e['queryVelocities'].detach().requires_grad_();offset=((q.positions-.5)*.1).detach().requires_grad_()
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def evaluate(state):
        return computeMdbcNoPenShiftWarp(state,ctx.properties,ctx.domain,spacing=0.5,queryVelocities=velocity,queryOffsets=offset,adjacency=ctx.adjacency)[0]
    a=evaluate(q);b=evaluate(replace(q,densities=None));close(a,b)
    for x,y in zip(torch.autograd.grad(a,(velocity,offset),torch.ones_like(a)),torch.autograd.grad(b,(velocity,offset),torch.ones_like(b))):close(x,y)
