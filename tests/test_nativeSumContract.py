"""Complete positive-kernel neighbor-sum field and execution contracts."""
from dataclasses import replace
import math,os
import pytest,torch
import warpSPHCore as sph
from _sum_contract import case,oracle


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('rank',[0,1,2])
def test_native_actual_field_and_classic_tangent_reverse_gradcheck(kernel,rank):
    D=1+list(sph.KernelFunctions).index(kernel)%3
    *_,v,states,run=case(D,rank,kernel)
    field=v[16].detach().double().requires_grad_();base=(*v[:16],field)
    assert torch.autograd.gradcheck(lambda f:run((*v[:16],f)),(field,),fast_mode=True,check_forward_ad=True)
    if v[0].dtype==torch.float64:
        assert torch.autograd.gradcheck(lambda *args:run(args),base,fast_mode=True,check_forward_ad=True)
    direction=field.detach().cos().requires_grad_()
    def product(f,t):
        with torch.autograd.forward_ad.dual_level():
            return torch.autograd.forward_ad.unpack_dual(run((*v[:16],torch.autograd.forward_ad.make_dual(f,t)))).tangent
    assert torch.autograd.gradcheck(product,(field,direction),fast_mode=True)


@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('rank',[0,1,2])
@pytest.mark.parametrize('support',list(sph.SupportScheme))
def test_independent_gate_scalar_weighted_reverse_and_zero_geometry(dimension,rank,support):
    q,r,d,p,g,v,states,run=case(dimension,rank,support=support)
    for weighted in (False,True):
        actual=run(v);expected=oracle(v,d,p,g,q.kinds,r.kinds)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        seed=actual.detach().cos() if weighted else torch.ones_like(actual)
        bars=torch.autograd.grad(actual,v,seed,allow_unused=True);wanted=torch.autograd.grad(expected,v[16],seed)[0]
        torch.testing.assert_close(bars[16],wanted,rtol=2e-6,atol=2e-6)
        assert all(b is not None and not b.count_nonzero() for b in bars[:16])


@pytest.mark.parametrize('dtype',[torch.float16,torch.float32,torch.float64,torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8,torch.bool])
@pytest.mark.parametrize('shape',[(),(5,),(2,3),(2,1,1)])
def test_native_dtype_and_packed_shape_extensions(dtype,shape):
    q,r,d,p,g,v,states,run=case();v=list(v)
    field=torch.arange(4*math.prod(shape),device=v[0].device).reshape(4,*shape).to(dtype)
    if dtype.is_floating_point:field=field.requires_grad_()
    v[16]=field
    actual=run(tuple(v));expected=oracle(v,d,p,g,q.kinds,r.kinds)
    if len(shape)==3:expected=expected.flatten(1)
    assert actual.dtype==dtype
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    if dtype.is_floating_point:
        bars=torch.autograd.grad(actual,field,torch.ones_like(actual))[0]
        assert bars.isfinite().all()


@pytest.mark.parametrize('index,offset',[(torch.int32,torch.int32),(torch.int32,torch.int64),(torch.int64,torch.int32),(torch.int64,torch.int64)])
def test_sparse_duplicate_strided_determinism_and_topology_guard(index,offset):
    q,r,d,p,g,v,states,run=case()
    g.paddedJ=torch.tensor([-1,0,2,2,-1,3,-1],device=v[0].device,dtype=index)
    g.edgeOffsets=torch.tensor([1,4,5],device=v[0].device,dtype=offset);g.numNeighbors=torch.tensor([3,0,1],device=v[0].device,dtype=torch.int32)
    def stride(x):
        storage=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);storage[...,0]=x.detach();return storage[...,0].requires_grad_()
    v=tuple(stride(x) for x in v);prior=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for attempt in range(3):
            y=run(v);bars=torch.autograd.grad(y,v,torch.ones_like(y))
            if attempt==0:first=bars
            else:
                for a,b in zip(first,bars):torch.testing.assert_close(a,b,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(prior)
    y=run(v);g.paddedJ[1]=1
    with pytest.raises(RuntimeError,match='topology changed|modified by an inplace'):torch.autograd.grad(y,v,torch.ones_like(y))


def test_native_search_efficient_zero_and_metadata_guard():
    q,r,d,p,g,v,states,run=case()
    torch.testing.assert_close(run(v,adjacency=None),run(v),rtol=0,atol=0)
    y=run(v);bars=torch.autograd.grad(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype))
    assert all(not b.count_nonzero() for b in bars)
    y=run(v);q.kinds[0]=1
    with pytest.raises(RuntimeError,match='modified by an inplace'):torch.autograd.grad(y,v,torch.ones_like(y))


@pytest.mark.parametrize('sizes',[(0,4),(3,0),(0,0)])
def test_empty_populations_and_zero_reverse(sizes):
    from warpSPH.modules.util.wp_sum import warpSum
    q,r,d,p,g,v,states,run=case();q,r,d=states(v);n,m=sizes
    q=replace(q,**{a:getattr(q,a)[:n] for a in ('positions','supports','masses','densities','kinds')})
    r=replace(r,**{a:getattr(r,a)[:m] for a in ('positions','supports','masses','densities','kinds')})
    graph=sph.AdjacencyList(None,torch.empty(0,device=v[0].device,dtype=torch.int64),torch.zeros(n,device=v[0].device,dtype=torch.int32),torch.zeros(n,device=v[0].device,dtype=torch.int64),n,m)
    prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']='native'
    try:y=warpSum(q,p,d,v[16][:m],adjacency=graph,referenceParticles=r)
    finally:
        if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
        else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior
    assert y.shape==(n,) and not y.count_nonzero()
    for b in torch.autograd.grad(y,v,torch.ones_like(y),allow_unused=True):
        if b is not None:assert not b.count_nonzero()


def test_shared_roles_fields_and_geometry_only_native_dual():
    from warpSPH.modules.util.wp_sum import warpSum
    q,r,d,p,g,v,states,run=case();q,_,d=states(v)
    graph=sph.AdjacencyList(None,torch.arange(3,device=v[0].device).repeat(3),torch.full((3,),3,device=v[0].device,dtype=torch.int32),torch.arange(3,device=v[0].device)*3,3,3)
    def evaluate(x,h):
        qi=replace(q,positions=x,supports=h)
        return warpSum(qi,p,d,x,adjacency=graph)
    prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']='native'
    try:
        if v[0].dtype==torch.float64:
            assert torch.autograd.gradcheck(evaluate,(v[0],v[2]),fast_mode=True,check_forward_ad=True)
        else:
            y=evaluate(v[0],v[2]);bars=torch.autograd.grad(y,(v[0],v[2]),torch.ones_like(y))
            assert all(b.isfinite().all() for b in bars)
        with torch.autograd.forward_ad.dual_level():
            qi=replace(q,positions=torch.autograd.forward_ad.make_dual(v[0],v[0].detach().cos()))
            y=warpSum(qi,p,d,q.positions.detach().square(),adjacency=graph)
            tangent=torch.autograd.forward_ad.unpack_dual(y).tangent
        assert tangent is not None and not tangent.count_nonzero()
    finally:
        if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
        else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior


@pytest.mark.parametrize('dimension',[1,2,3])
@pytest.mark.parametrize('product',[False,True])
def test_capture_primal_reverse_and_native_tangent_reverse(dimension,product,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    q,r,d,p,g,v,states,run=case(dimension,rank=1)
    directions=tuple((x.detach().cos()*.02).requires_grad_() for x in v)
    values=(*v,*directions) if product else v
    def outputs():
        if product:
            with torch.autograd.forward_ad.dual_level():
                dual=[torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,directions)]
                y=torch.autograd.forward_ad.unpack_dual(run(tuple(dual))).tangent
        else:y=run(v)
        bars=torch.autograd.grad(y,values,torch.ones_like(y),allow_unused=True)
        return y,*(torch.zeros_like(x) if b is None else b for x,b in zip(values,bars))
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[10].neg_();v[16].add_(.1)
    graph.replay();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):wanted=outputs()
    torch.cuda.current_stream().wait_stream(stream)
    for a,b in zip(captured,wanted):torch.testing.assert_close(a,b,rtol=2e-6,atol=2e-6)


def test_complete_native_tangent_reverse_actual_gradcheck():
    if sph.get_torch_precision()!=torch.float64:pytest.skip('Full-state finite differences require FP64')
    q,r,d,p,g,v,states,run=case()
    direction=tuple((x.detach().cos()*.02).requires_grad_() for x in v)
    def product(*args):
        with torch.autograd.forward_ad.dual_level():
            dual=tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(args[:len(v)],args[len(v):]))
            return torch.autograd.forward_ad.unpack_dual(run(dual)).tangent
    assert torch.autograd.gradcheck(product,(*v,*direction),fast_mode=True)


@pytest.mark.parametrize('role',[4,5,6,7,12,13,14,15])
def test_sole_unread_state_retains_zero_dependency(role):
    q,r,d,p,g,v,states,run=case();v=tuple(x.detach().requires_grad_(i==role) for i,x in enumerate(v))
    y=run(v);bar=torch.autograd.grad(y.sum(),v[role])[0]
    torch.testing.assert_close(bar,torch.zeros_like(bar),rtol=0,atol=0)


def test_inference_primal_and_empty_component_extension():
    q,r,d,p,g,v,states,run=case()
    with torch.inference_mode():
        frozen=tuple(x.detach().clone() for x in v)
        for name in ('edgeOffsets','numNeighbors','paddedJ'):setattr(g,name,getattr(g,name).clone())
        actual=run(frozen);expected=oracle(frozen,d,p,g,q.kinds,r.kinds)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        zero=(*frozen[:16],frozen[16].new_empty((4,0)))
        assert run(zero).shape==(3,0)
