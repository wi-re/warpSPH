"""CRK material-density reference contracts and native derivative qualification."""
from dataclasses import replace
import os
import pytest
import torch
from warpSPHCore import (ParticleState,DomainDescription,KernelFunctions,OperationProperties,OperationDirection,
    SupportScheme,SPHContext,Corrections,CRKState,AdjacencyList,get_torch_precision,get_torch_index_dtype,get_torch_offset_dtype)
from warpSPHCore.autograd import launchOperator
from warpSPH.modules.crk.materialDensity import _SPEC
from warpSPH.modules.crk.native.nt_materialDensity import material_density

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def fixture(dim=2,dtype=None,n=5,*,kernel=KernelFunctions.Wendland2,alias=False):
    dtype=dtype or get_torch_precision();gen=torch.Generator(device=DEVICE).manual_seed(123+dim)
    def rand(*shape):return torch.rand(*shape,generator=gen,device=DEVICE,dtype=dtype)
    def state():
        return ParticleState(.1+.7*rand(n,dim),.8+.2*rand(n),.5+rand(n),torch.zeros(n,device=DEVICE,dtype=torch.int32),.8+rand(n))
    q=state();r=q if alias else state()
    c=CRKState(.8+.2*rand(n),.1*rand(n,dim),rand(n,dim)*.02,rand(n,dim,dim)*.02)
    domain=DomainDescription(torch.zeros(dim,device=DEVICE,dtype=dtype),torch.ones(dim,device=DEVICE,dtype=dtype),torch.ones(dim,device=DEVICE,dtype=torch.bool),dim)
    counts=torch.full((n,),n,device=DEVICE,dtype=torch.int32)
    adj=AdjacencyList(None,torch.arange(n,device=DEVICE,dtype=torch.int64).repeat(n),counts,torch.arange(n,device=DEVICE,dtype=torch.int64)*n,n,n,numEdges=n*n)
    ids=(torch.arange(n,device=DEVICE)%2).to(torch.int32)
    volume=.3+rand(n)
    ctx=SPHContext(q,OperationProperties(kernel=kernel,supportMode=SupportScheme.Scatter,operationMode=OperationDirection.AllToAll),domain,adj,r,Corrections(volumes=(volume,volume),crk=c))
    values=(q.positions,r.positions,q.supports,r.supports,q.masses,r.masses,volume,c.A,c.B,domain.min,domain.max)
    return ctx,ids,values


def unpack(ctx,values):
    qx,rx,qh,rh,qm,rm,v,A,B,lo,hi=values
    q=replace(ctx.query,positions=qx,supports=qh,masses=qm)
    r=replace(ctx.reference,positions=rx,supports=rh,masses=rm)
    c=replace(ctx.corrections,volumes=(v,v),crk=replace(ctx.corrections.crk,A=A,B=B))
    return replace(ctx,query=q,reference=r,domain=replace(ctx.domain,min=lo,max=hi),corrections=c)


def call(ctx,ids,policy,backend,*values):
    ctx=unpack(ctx,values)
    if backend=='native':return material_density(ctx,ids,policy)
    adj=ctx.adjacency
    if adj is not None:
        adj=AdjacencyList(None,adj.paddedJ.to(get_torch_index_dtype()),adj.numNeighbors,adj.edgeOffsets.to(get_torch_offset_dtype()),adj.numRows,adj.numCols,numEdges=adj.numEdges)
        ctx=replace(ctx,adjacency=adj)
    return launchOperator(_SPEC,ctx,ids=ids,policy=policy)


def tolerance(dtype):return dict(rtol=4e-4 if dtype==torch.float32 else 2e-10,atol=4e-4 if dtype==torch.float32 else 2e-10)
def close(a,b):torch.testing.assert_close(a,b,**tolerance(a.dtype))


def check(ctx,ids,policy,values):
    values=tuple(v.detach().requires_grad_() for v in values)
    fn=lambda *v:call(ctx,ids,policy,'native',*v)
    out=fn(*values);expected=call(ctx,ids,policy,'warp',*values)
    close(out,expected)
    bar=torch.sin(torch.arange(out.numel(),device=out.device,dtype=out.dtype)+.2)
    actual=torch.autograd.grad(out,values,bar);reference=torch.autograd.grad(expected,values,bar)
    for k,(a,b) in enumerate(zip(actual,reference)):torch.testing.assert_close(a,b,**tolerance(a.dtype),msg=lambda msg:f'input {k}: {msg}')
    directions=tuple(torch.cos(v.detach()+.2)*.03 for v in values)
    tangent=torch.func.jvp(fn,values,directions)[1]
    close((tangent*bar).sum(),torch.stack([(a*b).sum() for a,b in zip(actual,directions)]).sum())
    # A separate scalar backward API check, in addition to weighted VJP seeds.
    call(ctx,ids,policy,'native',*values).sum().backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in values)
    return actual


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('policy',[1,2])
@pytest.mark.parametrize('kernel',[KernelFunctions.Wendland2,KernelFunctions.CubicSpline,KernelFunctions.Gaussian])
def test_all_inputs_backward_vjp_and_joint_jvp(dim,policy,kernel):
    ctx,ids,values=fixture(dim,kernel=kernel)
    check(ctx,ids,policy,values)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('policy',[1,2])
def test_gradcheck_backward_and_forward(dim,policy):
    ctx,ids,values=fixture(dim,torch.float64,n=3)
    values=tuple(v.detach().requires_grad_() for v in values)
    fn=lambda *v:call(ctx,ids,policy,'native',*v)
    assert torch.autograd.gradcheck(fn,values,fast_mode=True,check_forward_ad=True)


@pytest.mark.parametrize('policy',[1,2])
@pytest.mark.parametrize('separation',[0.,.5,2.**-25])
def test_origin_periodic_cut_and_sub_ulp_value_gradient(policy,separation):
    ctx,ids,values=fixture()
    if separation==2.**-25 and values[0].dtype==torch.float64:separation=2.**-54
    values[0][0]=0;values[1][0]=separation
    check(ctx,ids,policy,values)


@pytest.mark.parametrize('policy',[1,2])
def test_wide_csr_prefixes_masks_noncontiguous_and_zero_denominator(policy):
    for index_type,offset_type in ((torch.int32,torch.int32),(torch.int32,torch.int64),(torch.int64,torch.int32),(torch.int64,torch.int64)):
        ctx,ids,values=fixture()
        a=ctx.adjacency
        a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ,a.paddedJ.new_full((4,),-1))).to(index_type)
        a.edgeOffsets=(a.edgeOffsets+3).to(offset_type);a.numNeighbors[1]=0
        values=list(values)
        for k in (0,1,8):values[k]=values[k].T.contiguous().T
        values[6][ids==1]=0  # policy 1 has a zero denominator on odd rows
        actual=check(ctx,ids,policy,values)
        assert all(torch.isfinite(v).all() for v in actual)


@pytest.mark.parametrize('policy',[1,2])
@pytest.mark.parametrize('n',[0,1])
def test_empty_populations_and_self_aliasing(policy,n):
    ctx,ids,values=fixture(2,n=n,alias=True)
    values=tuple(v.detach().requires_grad_() for v in values)
    # Keep both geometry/mass occurrences attached to the same leaf input.
    values=(values[0],values[0],values[2],values[2],values[4],values[4],*values[6:])
    fn=lambda *v:call(ctx,ids,policy,'native',*v)
    out=fn(*values);expected=call(ctx,ids,policy,'warp',*values);close(out,expected)
    for a,b in zip(torch.autograd.grad(out.sum(),values),torch.autograd.grad(expected,values,torch.ones(expected.shape,device=expected.device,dtype=expected.dtype))):close(a,b)
    tangent=torch.func.jvp(fn,values,tuple(torch.ones_like(v)*.01 for v in values))[1]
    assert tangent.shape==out.shape and torch.isfinite(tangent).all()


@pytest.mark.parametrize('policy',[1,2])
def test_unused_fields_and_material_mask(policy):
    ctx,ids,values=fixture()
    ignored=(ctx.query.densities,ctx.reference.densities,ctx.corrections.crk.gradA,ctx.corrections.crk.gradB)
    for v in ignored:v.requires_grad_()
    values=tuple(v.detach().requires_grad_() for v in values)
    native=call(ctx,ids,policy,'native',*values);reference=call(ctx,ids,policy,'warp',*values)
    for a,b in zip(torch.autograd.grad(native.sum(),ignored),torch.autograd.grad(reference.sum(),ignored)):
        close(a,b);assert torch.count_nonzero(a)==0
    if policy==1:
        g=torch.autograd.grad(call(ctx,ids,policy,'native',*values)[0],values[5])[0]
        assert torch.count_nonzero(g[ids!=ids[0]])==0


@pytest.mark.parametrize('policy',[1,2])
def test_reference_first_order_contract_and_transform_limits(policy):
    ctx,ids,values=fixture()
    values=tuple(v.detach().requires_grad_() for v in values)
    expected=call(ctx,ids,policy,'warp',*values)
    g=torch.autograd.grad(expected.sum(),values,create_graph=True)
    assert all(not v.requires_grad for v in g)
    native=call(ctx,ids,policy,'native',*values)
    g=torch.autograd.grad(native.sum(),values,create_graph=True)
    with pytest.raises(NotImplementedError,match='first-order'):
        torch.autograd.grad(torch.stack([v.sum() for v in g]).sum(),values)
    for backend in ('warp','native'):
        fn=lambda *v:call(ctx,ids,policy,backend,*v)
        with pytest.raises((RuntimeError,NotImplementedError)):
            torch.autograd.grad(fn(*values),values,torch.ones((2,len(ids)),device=DEVICE,dtype=values[0].dtype),is_grads_batched=True)
    for transform in (lambda f:torch.func.vjp(f,*values),lambda f:torch.func.jvp(f,values,tuple(torch.ones_like(v) for v in values))):
        with pytest.raises(RuntimeError):transform(lambda *v:call(ctx,ids,policy,'warp',*v))


@pytest.mark.parametrize('policy',[1,2])
@pytest.mark.parametrize('size',[0,2])
def test_modern_batches_and_public_native_dispatch(policy,size,monkeypatch):
    ctx,ids,values=fixture()
    x=values[0].unsqueeze(0).expand(size,*values[0].shape).clone().requires_grad_()
    fn=lambda x:call(ctx,ids,policy,'native',x,*values[1:])
    expected=torch.stack([fn(v) for v in x]) if size else x.new_empty((0,len(ids)))
    def forbidden(*a,**kw):raise AssertionError('Warp launched from native density')
    import warp as wp
    monkeypatch.setattr(wp,'launch',forbidden)
    out=torch.vmap(fn)(x);close(out,expected)
    out.sum().backward();assert x.grad.shape==x.shape
    if size:
        pullback=torch.func.vjp(lambda x:fn(x),values[0])[1]
        assert torch.isfinite(pullback(torch.ones_like(out[0]))[0]).all()


@pytest.mark.parametrize('policy',[1,2])
def test_autosearch_and_compact_grid_input_order(policy,monkeypatch):
    from warpSPHCore.radiusSearch.compactHash import buildCompactHashMap
    ctx,ids,values=fixture()
    fixed=call(ctx,ids,policy,'native',*values)
    grid=buildCompactHashMap(ctx.query.positions,ctx.reference.positions,ctx.query.supports,ctx.reference.supports,ctx.domain.periodic,ctx.domain,SupportScheme.SuperSymmetric,len(ids)+1)
    import warp as wp
    def forbidden(*args,**kwargs):raise AssertionError('native density auto-search launched Warp')
    monkeypatch.setattr(wp,'launch',forbidden)
    auto=replace(ctx,adjacency=None)
    close(call(auto,ids,policy,'native',*values),fixed)
    values=tuple(v.detach().requires_grad_() for v in values)
    fn=lambda *v:call(auto,ids,policy,'native',*v)
    tangent=torch.func.jvp(fn,values,tuple(torch.ones_like(v)*.01 for v in values))[1]
    _,pullback=torch.func.vjp(fn,*values)
    assert all(torch.isfinite(g).all() for g in pullback(torch.ones_like(tangent)))
    close(call(replace(ctx,adjacency=grid),ids,policy,'native',*values),fixed)


@pytest.mark.parametrize('policy',[1,2])
def test_deterministic_products(policy):
    ctx,ids,values=fixture();values=tuple(v.detach().requires_grad_() for v in values)
    enabled=torch.are_deterministic_algorithms_enabled();warn_only=torch.is_deterministic_algorithms_warn_only_enabled()
    def gradients():return torch.autograd.grad(call(ctx,ids,policy,'native',*values).sum(),values)
    before=gradients()
    try:
        torch.use_deterministic_algorithms(True);during=gradients();repeat=gradients()
    finally:torch.use_deterministic_algorithms(enabled,warn_only=warn_only)
    for a,b,c in zip(before,during,repeat):close(a,b);torch.testing.assert_close(b,c,rtol=0,atol=0)


@pytest.mark.skipif(DEVICE!='cuda',reason='CUDA stream/capture contract')
@pytest.mark.parametrize('policy',[1,2])
def test_current_stream_capture_replay(policy,capture_without_device_gc):
    ctx,ids,values=fixture(3);values=tuple(v.detach().requires_grad_() for v in values)
    directions=tuple(torch.ones_like(v)*.01 for v in values)
    fn=lambda *v:call(ctx,ids,policy,'native',*v)
    def run():
        y=fn(*values);g=torch.autograd.grad(y.sum(),values)
        tangent=torch.func.jvp(fn,values,directions)[1]
        return y,g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):run()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):captured=run()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    out=run()
    close(captured[0],out[0]);close(captured[2],out[2])
    for a,b in zip(captured[1],out[1]):close(a,b)
    with torch.no_grad():values[4].mul_(1.1)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    out=run();close(captured[0],out[0]);close(captured[2],out[2])
    for a,b in zip(captured[1],out[1]):close(a,b)


@pytest.mark.parametrize('policy',['sameMaterial','massReplacement'])
def test_two_material_crk_simulation_matches_reference(policy,monkeypatch):
    """Primal simulation evidence; this does not qualify simulation gradients."""
    import importlib
    from warpSPH.runner import RunConfiguration
    from warpSPH.cases.compressible.twoGasSod import twoGasSodCase
    module=importlib.import_module('warpSPH.modules.crk.native.nt_materialDensity')
    original=module._launch;launches=[]
    def counted(*args,**kwargs):launches.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(module,'_launch',counted)
    def run(backend):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        config=RunConfiguration('twoGasSod',simulation=dict(device=DEVICE,dim=1,nx=64,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=False,show=False,quiet=True),solver=dict(scheme='CRKSPH',crkDensityPolicy=policy))
        return config.run(twoGasSodCase)
    reference=run('warp');assert not launches
    native=run('native');assert launches
    assert not reference.diverged and not native.diverged
    assert reference.nSteps==native.nSteps==3
    for key in ('positions','velocities','internalEnergies','densities','supports'):
        a=getattr(native.state.state,key);b=getattr(reference.state.state,key)
        torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-6)
        assert torch.isfinite(a).all()
