"""Expanded partition and retained work derivatives used by CRK's AD route."""
from dataclasses import replace
import pytest
import torch
from warpSPHCore import launchOperator,get_torch_precision,OperationDirection,AdjacencyList
from warpSPH.modules.compSPH.balance import _COMPSPH_BALANCE_TERM
from warpSPH.modules.compSPH.native.nt_balance import balance_spec
from warpSPH.modules.compSPH.native.nt_workReduction import reduce_rows
from warpSPH.modules.eos.materials import uniformMaterialTable
from test_nativeCRKAD import problem,packed,bars_for,tolerance,call,DEVICE


def partition(ctx,e,backend,scheme,ap,av,dt,gamma):
    spec=balance_spec(_COMPSPH_BALANCE_TERM) if backend=='native' else _COMPSPH_BALANCE_TERM
    return launchOperator(spec,ctx,**{k:e[k] for k in ('queryVelocities','referenceVelocities',
        'queryEnergies','referenceEnergies','queryPressures','referencePressures')},
        pairWisePressureAccel=ap,pairWiseViscosityAccel=av,dt=dt,gamma=gamma,energyScheme=scheme,
        materialTable=ctx.query.positions.new_empty(0) if backend=='native' else uniformMaterialTable(DEVICE),
        queryMaterials=ctx.query.kinds,referenceMaterials=ctx.reference.kinds)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('scheme',range(6))
def test_expanded_partition_all_inputs_native_vjp_and_jvp(dim,scheme):
    ctx,e=problem(dim)
    x,_,unpack=packed(ctx,e)
    _,ap,av,_=call(ctx,e,'native')
    ap=ap.detach().requires_grad_();av=av.detach().requires_grad_()
    dt=ap.new_tensor([.2],requires_grad=True);gamma=ap.new_tensor([5/3],requires_grad=True)
    args=(*x,ap,av,dt,gamma)
    def f(backend):
        def evaluate(*v):
            c,ex=unpack(v[:32]);return partition(c,ex,backend,scheme,*v[32:])
        return evaluate
    a,b=f('native')(*args),f('warp')(*args);bar=bars_for((a,))[0]
    torch.testing.assert_close(a,b,**tolerance(a.dtype))
    ga=torch.autograd.grad(a,args,bar,allow_unused=True,materialize_grads=True);gb=torch.autograd.grad(b,args,bar,allow_unused=True,materialize_grads=True)
    for i,(u,v) in enumerate(zip(ga,gb)):torch.testing.assert_close(u,v,**tolerance(u.dtype),msg=lambda m:f'input {i}: {m}')
    ds=tuple(torch.cos(v+.1*i)*.01 for i,v in enumerate(args))
    _,t=torch.func.jvp(f('native'),tuple(v.detach() for v in args),ds)
    torch.testing.assert_close((t*bar).sum(),sum((g*d).sum() for g,d in zip(ga,ds)),**tolerance(a.dtype))


def reduction_problem(dim=2,dtype=None):
    ctx,e=problem(dim,dtype=dtype or get_torch_precision())
    n=len(ctx.query.positions);nr=len(ctx.reference.positions)
    # The reducer takes global self-population velocities and a subset of rows.
    v=e['referenceVelocities'].detach().requires_grad_()
    w=(torch.arange(n*nr*dim,device=DEVICE,dtype=v.dtype).reshape(n*nr,dim).sin().add(.21)*.3).requires_grad_()
    entropy=(torch.arange(nr,device=DEVICE,dtype=v.dtype).cos()+.4).requires_grad_()
    return ctx.adjacency,v,w,entropy,2


def oracle(a,v,w,entropy,start):
    n=a.numRows
    out=[]
    for i in range(n):
        begin=int(a.edgeOffsets[i]);count=int(a.numNeighbors[i]);j=a.paddedJ[begin:begin+count].long()
        dot=((v[j]-v[i+start])*w[begin:begin+count]).sum(-1)
        if entropy is not None:
            si,sj=entropy[i+start],entropy[j]
            f=torch.where(dot>0,sj.abs(),si.abs())/(si.abs()+sj.abs()).clamp_min(torch.finfo(v.dtype).tiny)
            f=torch.where((dot.abs()>1e-15)&((si-sj).abs()>1e-15),f,.5)
            dot=f*dot
        out.append(dot.sum())
    return torch.stack(out) if out else v.new_empty((0,))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('entropy',[False,True])
def test_retained_work_products_match_independent_equations(dim,entropy):
    a,v,w,s,start=reduction_problem(dim)
    inputs=(v,w,s) if entropy else (v,w)
    f=lambda *x:reduce_rows(a,x[0],x[1],start,x[2] if entropy else None)
    y=f(*inputs);expected=oracle(a,v,w,s if entropy else None,start);bar=bars_for((y,))[0]
    ga=torch.autograd.grad(y,inputs,bar);gb=torch.autograd.grad(expected,inputs,bar)
    for u,z in zip(ga,gb):torch.testing.assert_close(u,z,**tolerance(u.dtype))
    ds=tuple(torch.cos(x+.2*i)*.01 for i,x in enumerate(inputs))
    _,t=torch.func.jvp(f,tuple(x.detach() for x in inputs),ds)
    torch.testing.assert_close((t*bar).sum(),sum((g*d).sum() for g,d in zip(ga,ds)),**tolerance(y.dtype))


@pytest.mark.parametrize('entropy',[False,True])
def test_reduction_preserves_higher_order_reference_contract(entropy):
    a,v,w,s,start=reduction_problem(1,torch.float64)
    inputs=(v,w,s) if entropy else (v,w)
    fn=lambda *x:reduce_rows(a,x[0],x[1],start,x[2] if entropy else None)
    assert torch.autograd.gradcheck(fn,inputs,check_forward_ad=True,rtol=2e-5,atol=2e-6)
    assert torch.autograd.gradgradcheck(fn,inputs,rtol=2e-5,atol=2e-6)
    scalar=lambda *x:fn(*x).square().sum()
    ref=lambda *x:oracle(a,x[0],x[1],x[2] if entropy else None,start).square().sum()
    # HVP via reverse-over-forward and forward-over-reverse; the product rule
    # boundary must retain dependence on primal inputs and on product seeds.
    ds=tuple(torch.cos(x)*.01 for x in inputs)
    for u,z in zip(torch.func.jvp(torch.func.grad(scalar,argnums=tuple(range(len(inputs)))),inputs,ds)[1],
                   torch.func.jvp(torch.func.grad(ref,argnums=tuple(range(len(inputs)))),inputs,ds)[1]):
        torch.testing.assert_close(u,z,rtol=2e-10,atol=2e-10)
    h=torch.func.grad(lambda *x:torch.func.jvp(scalar,x,ds)[1],argnums=tuple(range(len(inputs))))(*inputs)
    hr=torch.func.grad(lambda *x:torch.func.jvp(ref,x,ds)[1],argnums=tuple(range(len(inputs))))(*inputs)
    for u,z in zip(h,hr):torch.testing.assert_close(u,z,rtol=2e-10,atol=2e-10)


@pytest.mark.parametrize('entropy',[False,True])
def test_reduction_wide_prefix_empty_rows_and_unused_capacity(entropy):
    a,v,w,s,start=reduction_problem(2)
    a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ,a.paddedJ.new_full((2,),-1))).long()
    a.edgeOffsets=(a.edgeOffsets+3).long();a.numNeighbors[1]=0
    w=torch.cat((w.new_full((3,2),torch.nan),w.detach(),w.new_full((2,2),torch.nan))).requires_grad_()
    xs=(v,w,s) if entropy else (v,w)
    f=lambda *x:reduce_rows(a,x[0],x[1],start,x[2] if entropy else None)
    y=f(*xs);ref=oracle(a,v,w,s if entropy else None,start)
    torch.testing.assert_close(y,ref,**tolerance(y.dtype))
    ga=torch.autograd.grad(y.sum(),xs,create_graph=True);gb=torch.autograd.grad(ref.sum(),xs,create_graph=True)
    for u,z in zip(ga,gb):torch.testing.assert_close(u,z,**tolerance(u.dtype))
    assert ga[1][:3].count_nonzero()==0 and ga[1][-2:].count_nonzero()==0
    # Force the analytic product rule used by the higher-order boundary.
    for u,z in zip(torch.autograd.grad(sum(g.square().sum() for g in ga),xs,allow_unused=True),
                   torch.autograd.grad(sum(g.square().sum() for g in gb),xs,allow_unused=True)):
        if u is not None and z is not None:torch.testing.assert_close(u,z,**tolerance(u.dtype))


def test_reduction_transforms_and_empty_batches():
    a,v,w,s,start=reduction_problem(1,torch.float64)
    f=lambda x:reduce_rows(a,x,w.detach(),start,s.detach())
    batch=torch.stack((v.detach(),v.detach()+.02))
    torch.testing.assert_close(torch.vmap(f)(batch),torch.stack([f(x) for x in batch]))
    empty=batch[:0].clone().requires_grad_();out=torch.vmap(f)(empty)
    assert torch.autograd.grad(out.sum(),empty)[0].shape==empty.shape
    torch.testing.assert_close(torch.func.jacrev(f)(v),torch.func.jacfwd(f)(v),rtol=2e-10,atol=2e-10)


@pytest.mark.skipif(DEVICE!='cuda',reason='Select WARPSPH_TEST_DEVICE=cuda')
def test_expanded_products_capture_replay_and_native_dispatch(monkeypatch, capture_without_device_gc):
    import warp as wp
    def forbidden(*a,**k):raise AssertionError('Warp launch in native work products')
    monkeypatch.setattr(wp,'launch',forbidden)
    a,v,w,s,start=reduction_problem(2)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):torch.autograd.grad(reduce_rows(a,v,w,start,s).sum(),(v,w,s))
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):g=torch.autograd.grad(reduce_rows(a,v,w,start,s).sum(),(v,w,s))
    stream.synchronize()
    with torch.no_grad():v.add_(.01*v.cos())
    graph.replay();torch.cuda.current_stream().wait_stream(stream)
    fresh=torch.autograd.grad(reduce_rows(a,v,w,start,s).sum(),(v,w,s))
    for u,z in zip(g,fresh):torch.testing.assert_close(u,z,**tolerance(u.dtype))


def test_force_partition_work_reduction_chain_matches_reference():
    from test_nativeCRKOperators import fixture
    ctx,e=fixture(2,get_torch_precision(),equal=True)
    x,_,unpack=packed(ctx,e)
    dt=x[0].new_tensor([.002],requires_grad=True);gamma=dt.new_tensor([5/3],requires_grad=True)
    def f(backend):
        def evaluate(*v):
            c,ex=unpack(v[:32]);dt,gamma=v[32:]
            accel,ap,av,_=call(c,ex,backend)
            half=ex['queryVelocities']+.5*dt*accel
            fraction=partition(c,dict(ex,queryVelocities=half,referenceVelocities=half),backend,5,ap,av,dt,gamma)
            work=.7*fraction[:,None]*(ap+av)
            rate=reduce_rows(c.adjacency,half,work) if backend=='native' else oracle(c.adjacency,half,work,None,0)
            return accel,rate
        return evaluate
    args=(*x,dt,gamma);a,b=f('native')(*args),f('warp')(*args);bars=bars_for(a)
    for u,z in zip(a,b):torch.testing.assert_close(u,z,**tolerance(u.dtype))
    ga=torch.autograd.grad(a,args,bars,allow_unused=True,materialize_grads=True)
    gb=torch.autograd.grad(b,args,bars,allow_unused=True,materialize_grads=True)
    for u,z in zip(ga,gb):torch.testing.assert_close(u,z,**tolerance(u.dtype))
    directions=tuple(torch.cos(v+.1*i)*.01 for i,v in enumerate(args))
    _,t=torch.func.jvp(f('native'),tuple(v.detach() for v in args),directions)
    torch.testing.assert_close(sum((u*z).sum() for u,z in zip(t,bars)),sum((u*z).sum() for u,z in zip(ga,directions)),**tolerance(x[0].dtype))


def test_partition_native_products_and_first_order_contract(monkeypatch):
    import warp as wp
    from warpSPH.modules.compSPH.native import nt_balance_ad
    ctx,e=problem(2);x,_,unpack=packed(ctx,e)
    _,ap,av,_=call(ctx,e,'native');ap=ap.detach().requires_grad_();av=av.detach().requires_grad_()
    dt=ap.new_tensor([.002],requires_grad=True);gamma=ap.new_tensor([5/3],requires_grad=True)
    extension=nt_balance_ad.build();calls=[]
    class Proxy:
        def compatible_balance(self,*args):return extension.compatible_balance(*args)
        def compatible_balance_product(self,*args):calls.append(1);return extension.compatible_balance_product(*args)
    monkeypatch.setattr(nt_balance_ad,'build',lambda:Proxy())
    def forbidden(*a,**k):raise AssertionError('Warp launch in native partition')
    monkeypatch.setattr(wp,'launch',forbidden)
    y=partition(ctx,e,'native',5,ap,av,dt,gamma)
    g=torch.autograd.grad(y.sum(),(ap,dt),create_graph=True)
    with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(g[0].sum(),ap)
    torch.func.jvp(lambda p:partition(ctx,e,'native',5,p,av,dt,gamma),(ap,),(torch.ones_like(ap),))
    assert len(calls)==2


def test_higher_products_allow_reordered_rows_and_shared_edge_storage():
    a,v,w,s,start=reduction_problem(1,torch.float64)
    # Reverse row storage order, then share one row's edge range. Neither CSR
    # operation needs a sorted prefix; the analytic higher products must agree.
    a.edgeOffsets=a.edgeOffsets.flip(0).clone()
    a.edgeOffsets[1]=a.edgeOffsets[0]
    xs=(v,w,s)
    f=lambda *x:reduce_rows(a,x[0],x[1],start,x[2])
    ref=lambda *x:oracle(a,x[0],x[1],x[2],start)
    for u,z in zip(torch.func.hessian(lambda *x:f(*x).square().sum(),argnums=(0,1,2))(*xs),
                   torch.func.hessian(lambda *x:ref(*x).square().sum(),argnums=(0,1,2))(*xs)):
        for aa,bb in zip(u,z):torch.testing.assert_close(aa,bb,rtol=2e-9,atol=2e-9)


@pytest.mark.parametrize('entropy',[False,True])
def test_reduction_third_derivatives_legacy_batched_and_functional_jvp(entropy):
    a,v,w,s,start=reduction_problem(1,torch.float64)
    xs=(v,w,s) if entropy else (v,w)
    f=lambda *x:reduce_rows(a,x[0],x[1],start,x[2] if entropy else None)
    ref=lambda *x:oracle(a,x[0],x[1],x[2] if entropy else None,start)
    ds=tuple(torch.cos(x+.13*k)*.01 for k,x in enumerate(xs))
    torch.testing.assert_close(torch.autograd.functional.jvp(f,xs,ds)[1],torch.func.jvp(f,xs,ds)[1],rtol=2e-10,atol=2e-10)
    y=f(*xs);seeds=torch.stack((torch.ones_like(y),bars_for((y,))[0]))
    g=torch.autograd.grad(y,xs,seeds,is_grads_batched=True)
    expected=torch.autograd.grad(ref(*xs),xs,seeds,is_grads_batched=True)
    for u,z in zip(g,expected):torch.testing.assert_close(u,z,rtol=2e-10,atol=2e-10)
    def third(function):
        grad=torch.func.grad(lambda *x:function(*x).pow(3).sum(),argnums=tuple(range(len(xs))))
        def contraction(*x):
            hv=torch.func.jvp(grad,x,ds)[1]
            return sum((h*d).sum() for h,d in zip(hv,ds))
        return torch.func.grad(contraction,argnums=tuple(range(len(xs))))(*xs)
    for u,z in zip(third(f),third(ref)):torch.testing.assert_close(u,z,rtol=2e-9,atol=2e-9)
    old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        outputs=[torch.autograd.grad(f(*xs).sum(),xs) for _ in range(2)]
        for u,z in zip(*outputs):torch.testing.assert_close(u,z,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
