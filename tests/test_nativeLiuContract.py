"""Liu primal, detached scalar/weighted reverse and native first-order JVP."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from _liu_contract import case,oracle,close


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('correction',[False,True])
@pytest.mark.parametrize('volume',[False,True])
def test_all_kernel_scalar_weighted_reverse_and_duality(kernel,correction,volume):
    D=1+list(sph.KernelFunctions).index(kernel)%3
    q,r,d,p,g,v,run=case(D,kernel,correction,volume)
    for weighted in (False,True):
        actual=run(v);expected=run(v,backend='warp')
        assert not actual[-1].requires_grad and actual[-1].dtype==torch.int32
        for a,b in zip(actual,expected):close(a,b)
        seed=tuple(y.detach().cos() if weighted else torch.ones_like(y) for y in actual[:3])
        a=torch.autograd.grad(actual[:3],v,seed,allow_unused=True);b=torch.autograd.grad(expected[:3],v,seed,allow_unused=True)
        for x,y,z in zip(a,b,v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)
        direction=tuple(x.detach().sin()*.01 for x in v)
        with torch.autograd.forward_ad.dual_level():
            dual=tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))
            tangents=tuple(torch.autograd.forward_ad.unpack_dual(y).tangent for y in run(dual)[:3])
        close(sum((t*s).sum() for t,s in zip(tangents,seed)),sum((x*t).sum() for x,t in zip(a,direction) if x is not None))


@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
@pytest.mark.parametrize('volume',[False,True])
def test_independent_equation_and_actual_gradcheck(dimension,correction,volume):
    q,r,d,p,g,v,run=case(dimension,correction=correction,volume=volume)
    expected=oracle(v,d,correction,volume);actual=run(v)[:3]
    for a,b in zip(actual,expected):close(a,b)
    seed=tuple(y.detach().cos() for y in actual)
    a=torch.autograd.grad(actual,v,seed,allow_unused=True);b=torch.autograd.grad(expected,v,seed,allow_unused=True)
    for x,y,z in zip(a,b,v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)
    if v[0].dtype==torch.float64:
        assert torch.autograd.gradcheck(lambda *x:run(x)[:3],v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('direction',[sph.OperationDirection.FluidToGhost,sph.OperationDirection.BoundaryToGhost,sph.OperationDirection.TrueAllToToAll])
@pytest.mark.parametrize('support',[sph.SupportScheme.Gather,sph.SupportScheme.Scatter])
def test_reference_masks_scatter_semantics_and_calibration(direction,support):
    q,r,d,p,g,v,run=case();p=replace(p,operationMode=direction,supportMode=support,calibrateNormalization=True,n_h=1.8)
    a=run(v,properties=p);b=run(v,backend='warp',properties=p)
    for x,y in zip(a,b):close(x,y)
    for x,y,z in zip(torch.autograd.grad(a[:3],v,tuple(torch.ones_like(x) for x in a[:3]),allow_unused=True),torch.autograd.grad(b[:3],v,tuple(torch.ones_like(x) for x in b[:3]),allow_unused=True),v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_determinism_zero_and_mutation(widths):
    q,r,d,p,g,v,run=case();g.paddedJ=g.paddedJ.to(widths[0]);g.edgeOffsets=g.edgeOffsets.to(widths[1]);g.numNeighbors[1]=0;g.paddedJ[1]=g.paddedJ[0]
    def strided(x):
        t=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);t[...,0]=x.detach();return t[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);prior=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        gradients=[]
        for _ in range(3):
            y=run(v);gradients.append(torch.autograd.grad(y[:3],v,tuple(torch.ones_like(x) for x in y[:3]),allow_unused=True))
        for x,y in zip(gradients[0],gradients[-1]):
            if x is not None:torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(prior)
    y=run(v);bars=torch.autograd.grad(y[:3],v,tuple(torch._efficientzerotensor(x.shape,device=x.device,dtype=x.dtype) for x in y[:3]),allow_unused=True)
    assert all(x is None or not x.count_nonzero() for x in bars)
    y=run(v);g.paddedJ[0]=2
    with pytest.raises(RuntimeError,match='modified by an inplace|topology changed'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)
    y=run(v);g.paddedJ=g.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y[0].sum(),v,allow_unused=True)


@pytest.mark.parametrize('size',[0,1,3])
def test_empty_prefix_search_and_first_order_scope(size):
    q,r,d,p,g,v,run=case();v=list(v);v[0]=v[0][:size]
    for k in (10,11,12,13,17):v[k]=v[k][:size]
    v=tuple(v);a=run(v);b=run(v,adjacency=None)
    for x,y in zip(a,b):close(x,y)
    if size:
        with torch.autograd.forward_ad.dual_level():
            y=run(tuple(torch.autograd.forward_ad.make_dual(x,torch.ones_like(x)) for x in v))[0]
            tangent=torch.autograd.forward_ad.unpack_dual(y).tangent
        with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(tangent.sum(),v,allow_unused=True)
        with torch.autograd.forward_ad.dual_level():
            with pytest.raises(NotImplementedError,match='JVPSpec'):run(tuple(torch.autograd.forward_ad.make_dual(x,torch.ones_like(x)) for x in v),backend='warp')


@pytest.mark.parametrize('dimension',[1,2,3])
def test_capture_primal_reverse_and_jvp(dimension,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    *_,v,run=case(dimension);direction=tuple(x.detach().cos()*.01 for x in v)
    def outputs():
        y=run(v);bars=torch.autograd.grad(y[:3],v,tuple(torch.ones_like(x) for x in y[:3]),allow_unused=True)
        with torch.autograd.forward_ad.dual_level():
            tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))[:3])
        return *y,*[torch.zeros_like(x) if b is None else b for x,b in zip(v,bars)],*tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[16].add_(.1);v[10].add_(.02)
    graph.replay();torch.cuda.synchronize();expected=outputs()
    for x,y in zip(captured,expected):close(x,y)


@pytest.mark.parametrize('sync_free',[False,True])
def test_full_rank_public_mls_solve_composition(sync_free,monkeypatch):
    from types import SimpleNamespace
    from warpSPH.modules.liu.interp import interpolateLiuLiu
    q,r,d,p,g,v,run=case(correction=False,volume=False)
    # A genuinely full-rank stencil; the sparse generic fixture has a row
    # with only two contributing references, so its 3x3 pinv is rank sensitive.
    v=list(v)
    v[0]=v[0].new_tensor([[.01,.02],[.05,-.07],[-.03,.09]]).requires_grad_()
    v[1]=v[1].new_tensor([[-.3,-.3],[.3,-.3],[-.3,.3],[.3,.3]]).requires_grad_()
    v[3]=torch.full_like(v[3],1.2).requires_grad_();v=tuple(v)
    def evaluate(values,backend):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        ref=replace(r,positions=values[1],supports=values[3],masses=values[5],densities=values[7])
        domain=replace(d,min=values[8],max=values[9]);config=SimpleNamespace(kernel=p.kernel,domain=domain)
        result=interpolateLiuLiu(values[0],ref,values[16],config,adjacency=g,neighbor_threshold=0,direction=p.operationMode,determinantThreshold=1e-3,syncFree=sync_free)
        assert torch.linalg.cond(result[3]).max()<100
        assert result[-1].all()
        return result[:2]
    a=evaluate(v,'native');b=evaluate(v,'warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(x.detach().cos() for x in a)
    ga=torch.autograd.grad(a,v,seed,allow_unused=True);gb=torch.autograd.grad(b,v,seed,allow_unused=True)
    for x,y,z in zip(ga,gb,v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)


@pytest.mark.parametrize('separation',['self','near','cutoff','outside','interior'])
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.ViscosityKernel])
def test_kernel_boundary_reverse_categories(separation,kernel):
    q,r,d,p,g,v,run=case(kernel=kernel);v=list(v);d.periodic.zero_()
    delta={'self':0.,'near':1e-8,'cutoff':.8,'outside':.81,'interior':.3}[separation]
    v[0]=torch.zeros_like(v[0]);v[0][:,0]=delta;v[1]=torch.zeros_like(v[1]);v[3]=torch.full_like(v[3],.8)
    v=tuple(x.detach().requires_grad_() for x in v)
    a=run(v);b=run(v,backend='warp')
    for x,y in zip(a,b):close(x,y)
    seed=tuple(torch.linspace(.1,.7,x.numel(),device=x.device,dtype=x.dtype).reshape_as(x) for x in a[:3])
    ga=torch.autograd.grad(a[:3],v,seed,allow_unused=True)
    gb=torch.autograd.grad(b[:3],v,seed,allow_unused=True)
    if kernel is sph.KernelFunctions.ViscosityKernel and separation=='near':
        from _liu_roundoff import viscosity_bounds,viscosity_decimal_values
        bounds,value_bounds=viscosity_bounds(v,seed);exact=viscosity_decimal_values(v)
        for output,budget,wanted in zip(a[:3],value_bounds,exact):
            assert ((output-wanted).abs()<=budget).all()
        for output,budget,wanted in zip(b[:3],value_bounds,exact):
            assert ((output-wanted).abs()<=budget).all()
        for x,y,z,budget in zip(ga,gb,v,bounds):
            x=torch.zeros_like(z) if x is None else x;y=torch.zeros_like(z) if y is None else y
            assert torch.equal(torch.isfinite(x),torch.isfinite(y))
            assert torch.equal(torch.isnan(x),torch.isnan(y))
            assert ((x-y).abs()<=budget+5e-10*(1+y.abs())).all()
    else:
        for x,y,z in zip(ga,gb,v):close(torch.zeros_like(z) if x is None else x,torch.zeros_like(z) if y is None else y)


def test_borrowed_grid_reverse_and_jvp_match_fixed_csr(monkeypatch):
    from test_nativeBorrowedGrid import fixture
    from warpSPH.modules.liu.wp_mat import computeLiuMatricesWarp
    q,r,d,p,slots,grid,g=fixture(2,.43)
    v=tuple(x.detach().requires_grad_() for x in (q.positions,r.positions,r.supports,r.masses,r.densities,d.min,d.max))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def run(values,adj):
        ref=replace(r,positions=values[1],supports=values[2],masses=values[3],densities=values[4])
        return computeLiuMatricesWarp(values[0],ref,values[4].square(),p,replace(d,min=values[5],max=values[6]),adjacency=adj)
    a=run(v,grid);b=run(v,g)
    for x,y in zip(a,b):close(x,y)
    seed=tuple(torch.ones_like(x) for x in a[:3]);ga=torch.autograd.grad(a[:3],v,seed);gb=torch.autograd.grad(b[:3],v,seed)
    for x,y in zip(ga,gb):close(x,y)
    direction=tuple(torch.full_like(x,.01) for x in v)
    with torch.autograd.forward_ad.dual_level():
        dual=tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction))
        tangent=tuple(torch.autograd.forward_ad.unpack_dual(x).tangent for x in run(dual,grid)[:3])
    close(sum((x*y).sum() for x,y in zip(tangent,seed)),sum((x*y).sum() for x,y in zip(ga,direction)))
