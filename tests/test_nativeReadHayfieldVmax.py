"""Read-Hayfield first-found maxima and sound-speed fallback products."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from test_nativeVsigContract import case as signal_case,compare,bars,equation
from _liu_contract import close


def case(dim=2,alias=False):return signal_case(dim,True,alias,maximum=True)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_scalar_weighted_reverse_jvp_and_aliases(dim,alias):
    ctx,v,states,run=case(dim,alias);arithmetic=None
    if alias and dim==1 and v[0].dtype==torch.float32:
        from _vsig_roundoff import assert_alias_roundoff
        arithmetic=lambda seed,*products:assert_alias_roundoff(v,ctx,seed,True,*products,maximum=True)
    compare(v,run,independent=None if alias else lambda x:equation(x,ctx,maximum=True),roundoff=arithmetic)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('alias',[False,True])
def test_actual_reverse_forward_gradcheck(dim,alias):
    ctx,v,states,run=case(dim,alias)
    if v[0].dtype!=torch.float64:pytest.skip('FP64 numerical derivative contract')
    assert torch.autograd.gradcheck(lambda *x:run(x),v,fast_mode=True,check_forward_ad=True,atol=3e-5,rtol=1e-3)


@pytest.mark.parametrize('support',list(sph.SupportScheme))
@pytest.mark.parametrize('dim',[1,2,3])
def test_support_policies_and_independent_equation(support,dim):
    ctx,v,states,run=case(dim);ctx.properties=replace(ctx.properties,supportMode=support);compare(v,run,independent=lambda x:equation(x,ctx,maximum=True))


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_kernel_parameter_independence(kernel):
    ctx,v,states,run=case(1+list(sph.KernelFunctions).index(kernel)%3);compare(v,run,properties=replace(ctx.properties,kernel=kernel))


def branch_case(branch):
    ctx,v,states,run=case(1);ctx.domain.periodic.zero_();adj=ctx.adjacency
    with torch.no_grad():
        v[0].fill_(.5);v[1].fill_(.25);v[1][2]=.75;v[2].fill_(1);v[3].fill_(1);v[8].zero_();v[9].zero_();v[10].fill_(2);v[11].fill_(3)
        adj.numNeighbors.zero_();adj.numNeighbors[0]=2;adj.paddedJ[:2]=adj.paddedJ.new_tensor([1,2])
        if branch=='negative':v[10][0]=1;v[11].fill_(-5)
        if branch=='zero':v[10][0]=0;v[11].zero_()
        if branch=='receding':v[9][1]=-3;v[9][2]=3
        if branch=='masked':ctx.query.kinds[0]=1;ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
        if branch=='empty':adj.numNeighbors.zero_()
        if branch=='nan_loser':v[9][2]=float('nan')
        if branch=='nan_first':v[9][1]=float('nan')
        if branch=='self_outside':adj.numNeighbors[0]=1;adj.paddedJ[0]=0;v[1][0]=2.
        if branch in ('cutoff','inside'):
            adj.numNeighbors[0]=1;v[1][1]=1.5 if branch=='cutoff' else torch.nextafter(v[0].new_tensor(1.5),v[0].new_tensor(.5))
        if branch in ('coincident','near'):
            adj.numNeighbors[0]=1;v[0].zero_();v[1][1]=0 if branch=='coincident' else 1e-16;v[8].fill_(1)
    return ctx,v,states,run


@pytest.mark.parametrize('branch',['tie','negative','zero','receding','masked','empty','nan_loser','self_outside','cutoff','inside','coincident','near'])
def test_first_found_and_fallback_branches(branch):
    ctx,v,states,run=branch_case(branch)
    compare(v,run,independent=None if branch=='masked' else lambda x:equation(x,ctx,maximum=True),categories=branch=='nan_loser')
    if branch in ('masked','empty'):
        y=run(v);g=bars(y,v,torch.ones_like(y));close(y,v[10]);close(g[10],torch.ones_like(v[10]));assert all(not z.count_nonzero() for k,z in enumerate(g) if k!=10)
    if branch in ('tie','zero','negative'):
        y=run(v);seed=torch.zeros_like(y);seed[0]=1;g=bars(y,v,seed);close(g[11][1],y.new_tensor(1));assert not g[11][2].count_nonzero()


def test_nan_first_winner_matches_reference_categories():
    ctx,v,states,run=branch_case('nan_first');a=run(v);b=run(v,backend='warp');close(a,b);assert a[0].isnan()
    for seed in (torch.ones_like(a),torch.zeros_like(a)):
        ga=bars(run(v),v,seed);gb=bars(run(v,backend='warp'),v,seed)
        for x,y in zip(ga,gb):
            close(x,y);assert torch.equal(x.isnan(),y.isnan());assert torch.equal(torch.isposinf(x),torch.isposinf(y));assert torch.equal(torch.isneginf(x),torch.isneginf(y))


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_sparse_strided_deterministic_and_metadata(widths):
    ctx,v,states,run=case();a=ctx.adjacency;a.paddedJ=torch.cat((a.paddedJ.new_full((3,),-1),a.paddedJ)).to(widths[0]);a.edgeOffsets=a.edgeOffsets.to(widths[1])+3;a.numNeighbors[2]=0;a.paddedJ[4]=a.paddedJ[5]
    def strided(x):
        z=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);z[...,0]=x.detach();return z[...,0].requires_grad_()
    v=tuple(strided(x) for x in v);compare(v,run,independent=lambda x:equation(x,ctx,maximum=True));old=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True);g=[bars(run(v),v,torch.ones_like(v[2])) for _ in range(3)]
        for x,y in zip(g[0],g[-1]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(old)
    y=run(v);a.paddedJ=a.paddedJ.clone()
    with pytest.raises(RuntimeError,match='topology changed'):torch.autograd.grad(y.sum(),v,allow_unused=True)


@pytest.mark.parametrize('dim',[1,2,3])
def test_fixed_prebuilt_and_implicit_grid_products(dim):
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(dim);q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    compare(v,run,adjacency=grid);compare(v,run,adjacency=None)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('grid',[False,True])
def test_capture_primal_reverse_and_jvp(dim,grid,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    ctx,v,states,run=case(dim)
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q,r,d=states(v)
        with torch.no_grad():fixed=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
        original=run;run=lambda values:original(values,adjacency=fixed)
    direction=tuple(x.detach().cos()*(k+1)*.001 for k,x in enumerate(v))
    def outputs():
        y=run(v);g=bars(y,v,torch.ones_like(y))
        with torch.autograd.forward_ad.dual_level():tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(torch.autograd.forward_ad.make_dual(x,t) for x,t in zip(v,direction)))).tangent
        return y,*g,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):outputs()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=outputs()
    with torch.no_grad():v[8].mul_(1.02);v[10].add_(.03)
    graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,outputs()):close(x,y)


def test_grid_cell_first_nan_does_not_flatten_global_winner():
    from warpSPHCore.radiusSearch import buildCompactHashMap
    ctx,v,states,run=case(1);ctx.domain.periodic.zero_();ctx.properties=replace(ctx.properties,operationMode=sph.OperationDirection.FluidToFluid)
    with torch.no_grad():
        v[0].fill_(1.5);v[1].fill_(.1);v[1][:4,0]=v[1].new_tensor([.9,1.1,1.2,2.1]);v[2].fill_(.8);v[3].fill_(.8);v[8].zero_();v[9].zero_();v[10].fill_(1);v[11].fill_(0);v[12].zero_();v[13].fill_(3)
        ctx.reference.kinds.fill_(1);ctx.reference.kinds[:4]=0
    q,r,d=states(v)
    with torch.no_grad():grid=buildCompactHashMap(q.positions.detach(),r.positions.detach(),q.supports.detach(),r.supports.detach(),d.periodic,d,mode=ctx.properties.supportMode)
    # Use the actual frozen cell member order, avoiding a stable-sort premise.
    order=grid.sortIndex.tolist();same=[j for j in order if j in (1,2)];assert len(same)==2
    with torch.no_grad():v[11][0]=2;v[11][3]=4;v[11][same[0]]=float('nan');v[11][same[1]]=10
    a=run(v,adjacency=grid);b=run(v,backend='warp',adjacency=grid);close(a,b);close(a[0],a.new_tensor(5.))
    seed=torch.zeros_like(a);seed[0]=1;ga=bars(a,v,seed);gb=bars(b,v,seed)
    for x,y in zip(ga,gb):close(x,y)
    close(ga[11][3],a.new_tensor(1));assert not ga[11][same[1]].count_nonzero()
    with torch.autograd.forward_ad.dual_level():
        dual=list(v);dual[11]=torch.autograd.forward_ad.make_dual(v[11],torch.ones_like(v[11]))
        tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(dual),adjacency=grid)).tangent
    close(tangent[0],a.new_tensor(1))


def test_fallback_sound_identity_and_zero_seed():
    ctx,v,states,run=branch_case('empty');y=run(v);g=bars(y,v,torch._efficientzerotensor(y.shape,device=y.device,dtype=y.dtype));assert all(not x.count_nonzero() for x in g)
    direction=torch.linspace(.1,.7,len(v[10]),device=v[10].device,dtype=v[10].dtype)
    with torch.autograd.forward_ad.dual_level():
        values=list(v);values[10]=torch.autograd.forward_ad.make_dual(v[10],direction)
        tangent=torch.autograd.forward_ad.unpack_dual(run(tuple(values))).tangent
    close(tangent,direction)
