"""Manual implicit-shifting edge values and inherited detached public scope."""
from dataclasses import replace
import os
import pytest,torch
import warpSPHCore as sph
from test_nativeShiftingOperators import fixture
from warpSPH.modules.shifting.wp_implicitShifting import computeShiftingPairTerms
from _liu_contract import close


def evaluate(state,domain,adj,kernel,backend):
    prior=os.environ.get('WARPSPH_FRONTEND_OPERATORS');os.environ['WARPSPH_FRONTEND_OPERATORS']=backend
    try:return computeShiftingPairTerms(state,domain,kernel,adj)
    finally:
        if prior is None:os.environ.pop('WARPSPH_FRONTEND_OPERATORS',None)
        else:os.environ['WARPSPH_FRONTEND_OPERATORS']=prior


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_values_gradient_and_hessian(kernel):
    dim=1+list(sph.KernelFunctions).index(kernel)%3;state,d,a,_=fixture(dim)
    native=evaluate(state,d,a,kernel,'native');warp=evaluate(state,d,a,kernel,'warp')
    for x,y in zip(native,warp):close(x,y)


@pytest.mark.parametrize('role',['position','support','lower','upper'])
def test_public_warp_returns_detached_values_and_native_rejects_reverse(role):
    state,d,a,_=fixture(2)
    target={'position':state.positions,'support':state.supports,'lower':d.min,'upper':d.max}[role];target.requires_grad_()
    values=evaluate(state,d,a,sph.KernelFunctions.Wendland2,'warp')
    assert all(not x.requires_grad and x.grad_fn is None for x in values)
    with pytest.raises(NotImplementedError,match='forward-only'):evaluate(state,d,a,sph.KernelFunctions.Wendland2,'native')


@pytest.mark.parametrize('role',['position','support','lower','upper'])
def test_public_warp_has_no_tangent_and_native_rejects_forward(role):
    state,d,a,_=fixture(2)
    with torch.autograd.forward_ad.dual_level():
        target={'position':state.positions,'support':state.supports,'lower':d.min,'upper':d.max}[role]
        dual=torch.autograd.forward_ad.make_dual(target,torch.ones_like(target)*.001)
        if role=='position':state=replace(state,positions=dual)
        elif role=='support':state=replace(state,supports=dual)
        elif role=='lower':d=replace(d,min=dual)
        else:d=replace(d,max=dual)
        values=evaluate(state,d,a,sph.KernelFunctions.Wendland2,'warp')
        assert all(torch.autograd.forward_ad.unpack_dual(x).tangent is None for x in values)
        with pytest.raises(NotImplementedError,match='forward-mode'):evaluate(state,d,a,sph.KernelFunctions.Wendland2,'native')


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
@pytest.mark.parametrize('separation',[0.,1e-16,1.])
def test_raw_origin_near_origin_and_cutoff(kernel,separation):
    state,d,a,_=fixture(1+list(sph.KernelFunctions).index(kernel)%3);d.periodic.zero_()
    state.positions[0].zero_();state.positions[1].zero_();state.positions[1,0]=separation;state.supports.fill_(1.)
    native=evaluate(state,d,a,kernel,'native');warp=evaluate(state,d,a,kernel,'warp')
    for x,y in zip(native,warp):close(x,y)


@pytest.mark.parametrize('dim',[2,3])
def test_manual_hessian_matvec_matches_qualified_core_operator(dim,monkeypatch):
    from warpSPH.modules.shifting.implicitShifting import _multiplyLaplacianBlock
    from warpSPH.math import scatter_sum
    state,d,a,_=fixture(dim);monkeypatch.setenv('WARPSPHCORE_OPERATORS','native')
    i,j=a.livePairs(backend='native');mask=i!=j;ii,jj=i[mask],j[mask];n=len(state.supports)
    results=[];direction=state.positions.cos()*.1
    for backend in ('native','warp'):
        K,J,H=evaluate(state,d,a,sph.KernelFunctions.Wendland2,backend);weighted=H[mask]*state.masses[jj,None,None]
        diagonal=scatter_sum(weighted,ii,dim=0,dim_size=n)
        results.append(_multiplyLaplacianBlock(diagonal,weighted,direction.flatten(),ii,jj,n,dim).view(n,dim))
    props=sph.OperationProperties(operation=sph.WarpOperation.Density,kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather)
    automatic=sph.warpOperationHVP(state,props,d,adjacency=a,tangentQueryPositions=direction,tangentReferencePositions=direction)
    close(results[0],results[1]);close(results[0],automatic)


def test_unused_state_fields_and_strided_pair_geometry():
    state,d,a,_=fixture(2);state.masses.fill_(float('nan'));state.densities.fill_(float('nan'));state.kinds.copy_(torch.arange(9,device=state.kinds.device)%3)
    def strided(x):
        v=torch.empty((*x.shape,2),device=x.device,dtype=x.dtype);v[...,0]=x;return v[...,0]
    state=replace(state,positions=strided(state.positions),supports=strided(state.supports));d=replace(d,min=strided(d.min),max=strided(d.max))
    for x,y in zip(evaluate(state,d,a,sph.KernelFunctions.Wendland2,'native'),evaluate(state,d,a,sph.KernelFunctions.Wendland2,'warp')):close(x,y)


@pytest.mark.parametrize('dim',[2,3])
def test_primal_cuda_capture_keeps_fixed_pair_ids(dim,capture_without_device_gc):
    if os.environ.get('WARPSPH_TEST_DEVICE','cpu')!='cuda':pytest.skip('CUDA execution contract')
    state,d,a,_=fixture(dim);a.livePairs(backend='native')
    def run():return evaluate(state,d,a,sph.KernelFunctions.Wendland2,'native')
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):run()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=run()
    state.positions.add_(.001);graph.replay();torch.cuda.synchronize()
    for x,y in zip(captured,run()):close(x,y)


@pytest.mark.parametrize('empty',[False,True])
def test_explicit_strided_duplicate_and_empty_pair_arrays(empty):
    state,d,a,_=fixture(2);index=sph.get_torch_index_dtype();device=state.positions.device
    rows=torch.tensor([] if empty else [0,0,4,6],device=device,dtype=index);columns=torch.tensor([] if empty else [1,1,3,7],device=device,dtype=index)
    def stride(x):
        out=torch.empty((len(x),2),device=device,dtype=x.dtype);out[:,0]=x;return out[:,0]
    counts=torch.bincount(rows.long(),minlength=9).to(torch.int32);offsets=(counts.long().cumsum(0)-counts).to(sph.get_torch_offset_dtype())
    a=sph.AdjacencyList(stride(rows),stride(columns),counts,offsets,9,9,numEdges=len(rows))
    actual=evaluate(state,d,a,sph.KernelFunctions.Wendland2,'native');expected=evaluate(state,d,a,sph.KernelFunctions.Wendland2,'warp')
    for x,y in zip(actual,expected):
        close(x,y);assert len(x)==len(rows)
        if not empty:close(x[0],x[1])
