"""First-order Owen moments: Warp VJP parity and independent JVP oracles."""
from dataclasses import replace
import os
import pytest
import torch
import warpSPHCore as sph
from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
from warpSPH.modules.adaptiveSupport.wp_materialPsi import computeMaterialPsi0Warp
from warpSPH.modules.adaptiveSupport.native.nt_support_ad import Options, moments
from warpSPH.modules.adaptiveSupport.native.nt_update import update
from test_nativeSupportOperators import fixture, SUPPORTS

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
DTYPE=sph.get_torch_precision()
TOL=4e-4 if DTYPE==torch.float32 else 3e-10


def close(a,b):
    torch.testing.assert_close(a,b,rtol=TOL,atol=TOL/5,equal_nan=True)


def geometry(q,r,domain):
    return (q.positions,r.positions,q.supports,r.supports,domain.min,domain.max)


def public(q,r,dom,adj,props,args):
    q=replace(q,positions=args[0],supports=args[2])
    r=replace(r,positions=args[1],supports=args[3])
    dom=replace(dom,min=args[4],max=args[5])
    return computePsi0Warp(q,props,dom,adjacency=adj,referenceParticles=r)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',SUPPORTS)
def test_warp_geometry_support_domain_vjp_and_native_jvp(monkeypatch,dim,support):
    q,r,dom,adj=fixture(dim)
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=support,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    bars=tuple(torch.linspace(.3,.8,7,device=DEVICE,dtype=DTYPE) for _ in range(2))
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=public(q,r,dom,adj,props,args)
        results.append((y,torch.autograd.grad(y,args,bars)))
    for a,b in zip(results[1][0],results[0][0]):close(a,b)
    for a,b in zip(results[1][1],results[0][1]):close(a,b)
    directions=tuple(torch.full_like(t,.013*(i+1)) for i,t in enumerate(args))
    _,jvp=torch.func.jvp(lambda *a:public(q,r,dom,adj,props,a),args,directions)
    close(sum((a*b).sum() for a,b in zip(jvp,bars)),
          sum((a*b).sum() for a,b in zip(results[1][1],directions)))
    with torch.autograd.forward_ad.dual_level():
        duals=tuple(torch.autograd.forward_ad.make_dual(a,d) for a,d in zip(args,directions))
        for y,expected in zip(public(q,r,dom,adj,props,duals),jvp):
            close(torch.autograd.forward_ad.unpack_dual(y).tangent,expected)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_all_kernel_vjps_retain_the_reference_adjoint(monkeypatch,kernel):
    q,r,dom,adj=fixture(2)
    # Keep singular/cusp kernels away from exact coincidence in this oracle.
    r.positions[0]=q.positions[0]+.07
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=kernel,supportMode=sph.SupportScheme.KernelMeanSymmetric,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=public(q,r,dom,adj,props,args)
        bars=tuple(torch.full_like(a,.7) for a in y)
        results.append(torch.autograd.grad(y,args,bars))
    for a,b in zip(results[1],results[0]):close(a,b)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('tabulated',[False,True])
def test_material_weight_and_coefficient_gradients(monkeypatch,dim,tabulated):
    q,_,dom,adj=fixture(dim)
    q.materials=torch.arange(len(q.masses),device=DEVICE,dtype=torch.int32)%2
    # Self population needs a matching CSR, with repeated references and prefix.
    n=len(q.masses)
    adj=replace(adj,paddedJ=torch.cat((adj.paddedJ[:5],torch.arange(n,device=DEVICE,dtype=adj.paddedJ.dtype).repeat(n))),
        numNeighbors=torch.full_like(adj.numNeighbors,n),edgeOffsets=5+torch.arange(n,device=DEVICE,dtype=adj.edgeOffsets.dtype)*n,
        numCols=n,numEdges=n*n)
    for t in (q.positions,q.supports,q.masses,q.densities):t.requires_grad_()
    coeff=q.supports.new_tensor([2.,-.6,.2,-1.7,.3,-.1],requires_grad=True)
    class Table:
        arrays={'gradMeta':[0.,0.,.5]}
        def tensors(self,device,dtype):return {'gradData':coeff}
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    inputs=(q.positions,q.supports,q.masses,q.densities,*((coeff,) if tabulated else ()))
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=computeMaterialPsi0Warp(q,props,dom,adjacency=adj,weighted=True,table=Table() if tabulated else None)
        bars=tuple(torch.linspace(.2,1.,n,device=DEVICE,dtype=DTYPE) for _ in y)
        results.append((y,torch.autograd.grad(y,inputs,bars)))
    for a,b in zip(results[1][0],results[0][0]):close(a,b)
    for a,b in zip(results[1][1],results[0][1]):close(a,b)
    def fn(*a):
        local=replace(q,positions=a[0],supports=a[1],masses=a[2],densities=a[3])
        local.materials=q.materials
        class LocalTable:
            arrays=Table.arrays
            def tensors(self,device,dtype):return {'gradData':a[4]}
        return computeMaterialPsi0Warp(local,props,dom,adjacency=adj,weighted=True,
                                      table=LocalTable() if tabulated else None)
    directions=tuple(torch.full_like(a,.01*(i+1)) for i,a in enumerate(inputs))
    jvp=torch.func.jvp(fn,inputs,directions)[1]
    close(sum((a*b).sum() for a,b in zip(jvp,bars)),
          sum((a*b).sum() for a,b in zip(results[1][1],directions)))
    eps=2e-3 if DTYPE==torch.float32 else 1e-5
    plus=fn(*(a+eps*d for a,d in zip(inputs,directions)))
    minus=fn(*(a-eps*d for a,d in zip(inputs,directions)))
    for a,p,m in zip(jvp,plus,minus):
        torch.testing.assert_close(a,(p-m)/(2*eps),rtol=2e-2 if DTYPE==torch.float32 else 2e-6,
                                   atol=5e-4 if DTYPE==torch.float32 else 2e-8)


def smooth_args(dim=2):
    # No zero rows, support knots, material ties or periodic cuts.
    q,r,dom,adj=fixture(dim)
    q=replace(q,positions=q.positions[:3]*.2+.2,supports=q.supports[:3]+.4,
        masses=q.masses[:3],densities=q.densities[:3],kinds=q.kinds[:3])
    r=replace(r,positions=r.positions*.2+.25,supports=r.supports+.4)
    adj=replace(adj,numRows=3,numNeighbors=adj.numNeighbors[:3].clone().fill_(11),edgeOffsets=adj.edgeOffsets[:3])
    return q,r,dom,adj


def torch_oracle(args,dim,weighted=False,coeff=None):
    qx,rx,qh,rh,lo,hi,*weights=args
    delta=qx[:,None]-rx[None]
    length=hi-lo
    delta=delta-length*torch.floor((delta+length/2)/length)
    radius=delta.square().sum(-1).sqrt()
    h=qh[:,None]
    x=radius/h
    exponent=3 if dim==1 else 4
    z=(1-x).clamp_min(0)
    C=(1.25,7/torch.pi,21/(2*torch.pi))[dim-1]
    W=C*z.pow(exponent)*(1+exponent*x)/h.pow(dim)
    G=(-C*exponent*(exponent+1)*x*z.pow(exponent-1)/h.pow(dim+1)).abs()
    weight=1.
    if weighted:
        qm,rm,qr,rr=weights[:4]
        weight=rm[None]*qr[:,None]/(qm[:,None]*rr[None])
    if coeff is not None:
        at=(x/.5).long().clamp(0,1)*3
        G=(coeff[at]+(coeff[at+1]+coeff[at+2]*x)*x).abs()
    else:G=qh[:,None].pow(dim+1)*G
    return ((weight*qh[:,None].pow(dim)*W).sum(1).pow(1/dim),
            (weight*G).sum(1).pow(1/dim))


@pytest.mark.parametrize('dim',[1,2,3])
def test_independent_finite_difference_jvp_and_vjp(monkeypatch,dim):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args(dim)
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    fn=lambda *a:public(q,r,dom,adj,props,a)
    expected=torch_oracle(args,dim)
    actual=fn(*args)
    bars=tuple(torch.linspace(.2,.8,3,device=DEVICE,dtype=DTYPE) for _ in actual)
    for a,b in zip(actual,expected):close(a,b)
    for a,b in zip(torch.autograd.grad(actual,args,bars),torch.autograd.grad(expected,args,bars,allow_unused=True,materialize_grads=True)):close(a,b)
    directions=tuple(torch.linspace(.01,.03,a.numel(),device=DEVICE,dtype=DTYPE).reshape_as(a) for a in args)
    jvp=torch.func.jvp(fn,args,directions)[1]
    oracle_jvp=torch.func.jvp(lambda *a:torch_oracle(a,dim),args,directions)[1]
    for a,b in zip(jvp,oracle_jvp):close(a,b)
    eps=2e-3 if DTYPE==torch.float32 else 1e-5
    plus=fn(*(a+eps*d for a,d in zip(args,directions)))
    minus=fn(*(a-eps*d for a,d in zip(args,directions)))
    for a,p,m in zip(jvp,plus,minus):
        torch.testing.assert_close(a,(p-m)/(2*eps),rtol=2e-2 if DTYPE==torch.float32 else 2e-6,atol=3e-4 if DTYPE==torch.float32 else 2e-8)
    if DTYPE==torch.float64:
        assert torch.autograd.gradcheck(fn,args,check_forward_ad=True)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('output',[0,1])
def test_self_only_singular_root_matches_warp(monkeypatch,dim,output):
    q,r,dom,adj=smooth_args(dim)
    q=replace(q,positions=q.positions[:1].clone().requires_grad_(),supports=q.supports[:1].clone().requires_grad_(),
        masses=q.masses[:1],densities=q.densities[:1],kinds=q.kinds[:1])
    adj=replace(adj,numRows=1,numCols=1,numEdges=1,paddedJ=adj.paddedJ.new_zeros(1),
        edgeOffsets=adj.edgeOffsets.new_zeros(1),numNeighbors=adj.numNeighbors.new_ones(1))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,operationMode=sph.OperationDirection.TrueAllToToAll)
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=computePsi0Warp(q,props,dom,adjacency=adj)[output]
        result.append(torch.autograd.grad(y,(q.positions,q.supports),torch.ones_like(y)))
    for a,b in zip(result[1],result[0]):close(a,b)


@pytest.mark.parametrize('grid',[False,True])
def test_caller_owned_storage_and_deterministic_products(monkeypatch,grid):
    from test_nativeBorrowedGrid import fixture as grid_fixture
    q,r,dom,props,slots,borrowed,full=grid_fixture(2,.9)
    adj=borrowed if grid else full
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    def forbidden(*a,**k):raise AssertionError('borrowed grid rebuilt adjacency')
    if grid:monkeypatch.setattr('warpSPH.modules.adaptiveSupport.native.nt_support.prepare_adjacency',forbidden)
    previous=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        bars=tuple(torch.linspace(.3,.8,7,device=DEVICE,dtype=DTYPE) for _ in range(2))
        a=torch.autograd.grad(public(q,r,dom,adj,props,args),args,bars)
        b=torch.autograd.grad(public(q,r,dom,adj,props,args),args,bars)
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0,equal_nan=True)
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp')
        expected=torch.autograd.grad(public(q,r,dom,adj,props,args),args,bars)
        for x,y in zip(a,expected):close(x,y)
    finally:torch.use_deterministic_algorithms(previous)


def test_inherited_reference_limits_are_explicit(monkeypatch):
    q,r,dom,adj=smooth_args()
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp')
    outputs=public(q,r,dom,adj,props,args)
    grads=torch.autograd.grad(outputs,args,tuple(torch.ones_like(t) for t in outputs),create_graph=True)
    assert not any(t.requires_grad for t in grads)
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(args[0],torch.ones_like(args[0]))
        with pytest.raises(NotImplementedError,match='no JVPSpec'):
            public(q,r,dom,adj,props,(dual,*args[1:]))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    grads=torch.autograd.grad(public(q,r,dom,adj,props,args),args,
        tuple(torch.ones(3,device=DEVICE,dtype=DTYPE) for _ in range(2)),create_graph=True)
    with pytest.raises(NotImplementedError,match='first-order'):
        torch.autograd.grad(sum(t.sum() for t in grads),args)


def test_moment_to_fused_controller_recurrence(monkeypatch):
    from warpSPH.modules.adaptiveSupport.owenLUT import linearInterpolateLUT
    from warpSPH.modules.adaptiveSupport.optimalSupportOwen import computeNewSupport
    q,r,dom,adj=smooth_args()
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    knots=q.supports.new_tensor([0.,2.,5.,10.]).double()
    values=knots*.7+1
    lo,hi=q.supports.new_tensor(.1),q.supports.new_tensor(2.)
    def run(backend):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        local=list(args)
        for _ in range(3):
            psi=public(q,r,dom,adj,props,local)[1]
            if backend=='native':h=update(psi,local[2],knots,values,4.,lo,hi)
            else:
                nh=linearInterpolateLUT(values,psi.double(),knots).to(psi.dtype)
                h=computeNewSupport(4.,nh,local[2]).clamp(min=lo*.25,max=hi*4)
            local[2]=h
        return h
    native=run('native');reference=run('warp')
    close(native,reference)
    for a,b in zip(torch.autograd.grad(native,args,torch.ones_like(native)),torch.autograd.grad(reference,args,torch.ones_like(reference))):close(a,b)


@pytest.mark.parametrize('direction',[sph.OperationDirection.AllToAll,sph.OperationDirection.FluidToFluid])
@pytest.mark.parametrize('calibrated',[False,True])
def test_masks_and_calibration_vjp_parity(monkeypatch,direction,calibrated):
    q,r,dom,adj=fixture(2)
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland4,supportMode=sph.SupportScheme.MeanSymmetric,
        operationMode=direction,calibrateNormalization=calibrated,n_h=3.)
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=public(q,r,dom,adj,props,args)
        result.append(torch.autograd.grad(y,args,tuple(torch.full_like(t,.7) for t in y)))
    for a,b in zip(result[1],result[0]):close(a,b)


@pytest.mark.parametrize('offset_dtype',[torch.int32,torch.int64])
@pytest.mark.parametrize('index_dtype',[torch.int32,torch.int64])
def test_derivative_address_widths_duplicates_and_noncontiguous_inputs(monkeypatch,offset_dtype,index_dtype):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args()
    # Duplicate an edge while retaining the original sparse prefix/gaps.
    ids=adj.paddedJ.clone();ids[6]=ids[5]
    adj=replace(adj,paddedJ=ids)
    args=tuple(torch.stack((t,t),-1)[...,0].requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    bars=tuple(torch.linspace(.2,.9,3,device=DEVICE,dtype=DTYPE) for _ in range(2))
    expected=torch.autograd.grad(public(q,r,dom,adj,props,args),args,bars)
    wide=replace(adj,paddedJ=adj.paddedJ.to(index_dtype),edgeOffsets=adj.edgeOffsets.to(offset_dtype))
    actual=torch.autograd.grad(public(q,r,dom,wide,props,args),args,bars)
    for a,b in zip(actual,expected):close(a,b)
    y=public(q,r,dom,wide,props,args)
    wide.numNeighbors[0]=0
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):
        torch.autograd.grad(y,args,bars)


@pytest.mark.parametrize('empty',['queries','references','rows'])
def test_empty_population_and_row_products(monkeypatch,empty):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args()
    if empty=='queries':
        q=replace(q,**{k:getattr(q,k)[:0] for k in ('positions','supports','masses','densities','kinds')})
        adj=replace(adj,numRows=0,numNeighbors=adj.numNeighbors[:0],edgeOffsets=adj.edgeOffsets[:0])
    elif empty=='references':
        r=replace(r,**{k:getattr(r,k)[:0] for k in ('positions','supports','masses','densities','kinds')})
        adj=replace(adj,numCols=0,numNeighbors=torch.zeros_like(adj.numNeighbors),paddedJ=adj.paddedJ[:0],edgeOffsets=torch.zeros_like(adj.edgeOffsets))
    else:adj=replace(adj,numNeighbors=torch.zeros_like(adj.numNeighbors))
    args=tuple(t.requires_grad_() for t in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    y=public(q,r,dom,adj,props,args)
    assert all(torch.count_nonzero(a)==0 for a in y)
    grads=torch.autograd.grad(y,args,tuple(torch.ones_like(a) for a in y))
    assert all(torch.count_nonzero(a)==0 for a in grads)
    jvp=torch.func.jvp(lambda *a:public(q,r,dom,adj,props,a),args,tuple(torch.ones_like(a) for a in args))[1]
    assert all(torch.count_nonzero(a)==0 for a in jvp)


def test_batched_first_order_transforms(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args()
    args=geometry(q,r,dom)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,operationMode=sph.OperationDirection.TrueAllToToAll)
    fn=lambda *a:public(q,r,dom,adj,props,a)
    for transform in (torch.func.jacrev,torch.func.jacfwd):
        actual=transform(fn,argnums=(0,2))(*args)
        expected=transform(lambda *a:torch_oracle(a,2),argnums=(0,2))(*args)
        for row,other in zip(actual,expected):
            for a,b in zip(row,other):close(a,b)
    batch=tuple(torch.stack((a,a+.001)) for a in args)
    for a,b in zip(torch.vmap(fn)(*batch),torch.vmap(lambda *a:torch_oracle(a,2))(*batch)):close(a,b)
    assert all(a.shape==(0,3) for a in torch.vmap(fn)(*(a[:0] for a in batch)))


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA caller stream and graph')
@pytest.mark.parametrize('borrowed',[False,True])
def test_vjp_jvp_stream_capture_replay_and_actual_dispatch(monkeypatch,borrowed, capture_without_device_gc):
    import warp as wp
    import importlib
    from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots,buildFixed
    module=importlib.import_module('warpSPH.modules.adaptiveSupport.native.nt_support_ad')
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args()
    if borrowed:
        slots=makeHashMapSlots(len(r.supports),dom,1.5,device=DEVICE,dtype=DTYPE,hashMapLength=1)
        slots.positions.copy_(r.positions);slots.supports.copy_(r.supports)
        adj=buildFixed(slots)
    args=tuple(a.requires_grad_() for a in geometry(q,r,dom))
    directions=tuple(torch.full_like(a,.02) for a in args)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    fn=lambda *a:public(q,r,dom,adj,props,a)
    extension=module.build();calls=[]
    class Recording:
        def __getattr__(self,name):
            def invoke(*a,**k):
                calls.append((name,k if k else (a[6] if name=='support_moment_product' else None)))
                return getattr(extension,name)(*a,**k)
            return invoke
    monkeypatch.setattr(module,'build',lambda:Recording())
    monkeypatch.setattr(wp,'launch',lambda *a,**k:pytest.fail('Warp launch during native moment AD'))
    def products():
        y=fn(*args)
        return y,torch.autograd.grad(y,args,tuple(torch.ones_like(a) for a in y)),torch.func.jvp(fn,args,directions)[1]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):products()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):result=products()
        for shift in (.002,-.003):
            with torch.no_grad():args[0].add_(shift)
            graph.replay()
            expected=torch_oracle(args,2)
            for a,b in zip(result[0],expected):close(a,b)
            bars=tuple(torch.ones_like(a) for a in expected)
            for a,b in zip(result[1],torch.autograd.grad(expected,args,bars,allow_unused=True,materialize_grads=True)):close(a,b)
            expected_jvp=torch.func.jvp(lambda *a:torch_oracle(a,2),args,directions)[1]
            for a,b in zip(result[2],expected_jvp):close(a,b)
    torch.cuda.current_stream().wait_stream(stream)
    assert any(name=='support_moments' for name,_ in calls)
    assert {False,True}<={value for name,value in calls if name=='support_moment_product'}


@pytest.mark.parametrize('weighted',[False,True])
def test_full_owen_grid_solve_derivatives(monkeypatch,weighted):
    from types import SimpleNamespace
    from warpSPH.configurations import CRKSPHConfig
    from warpSPH.modules.adaptiveSupport.owenLUT import computeOwen
    from warpSPH.modules.adaptiveSupport import optimalSupportOwen as solver
    from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots,buildFixed
    q,_,dom,_=smooth_args()
    materials=torch.tensor([0,1,0],device=DEVICE,dtype=torch.int32)
    slots=makeHashMapSlots(3,dom,4.,device=DEVICE,dtype=DTYPE,hashMapLength=1)
    slots.positions.copy_(q.positions);slots.supports.copy_(q.supports)
    grid=buildFixed(slots)
    lut=computeOwen.__new__(computeOwen);lut.dim=2;lut._nativeSupportTables={}
    lut.LUT=[q.supports.new_tensor([1.,2.,4.,6.]),[q.supports.new_zeros(4)],
             [q.supports.new_tensor([0.,2.,5.,10.])],[q.supports.new_zeros(4)]]
    for backend in ('warp','native'):
        monkeypatch.setitem(solver.PsiLUTs,(sph.KernelFunctions.Wendland2,2,'lattice',backend),lut)
    config=SimpleNamespace(kernel=sph.KernelFunctions.Wendland2,domain=dom,
        targetNeighbors=torch.pi*3**2,verletScale=1.4,supportMode=sph.SupportScheme.Gather)
    scheme=CRKSPHConfig(owenTable='lattice',owenMaterialWeights=weighted,
        adaptiveSupportIterations=3,adaptiveSupportThreshold=0.)
    args=tuple(a.requires_grad_() for a in (q.positions,q.supports,q.masses,q.densities))
    def solve(*a):
        state=replace(q,positions=a[0],supports=a[1],masses=a[2],densities=a[3]);state.materials=materials
        return solver.evaluateOptimalSupportOwen(state,config,scheme,grid=grid,gridRadius=4.,computeDensity=False)[1]
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=solve(*args)
        result.append((y,torch.autograd.grad(y,args,torch.ones_like(y),allow_unused=True,materialize_grads=True)))
    close(result[1][0],result[0][0])
    for a,b in zip(result[1][1],result[0][1]):close(a,b)
    d=tuple(torch.full_like(a,.01) for a in args)
    jvp=torch.func.jvp(solve,args,d)[1]
    close(jvp.sum(),sum((a*b).sum() for a,b in zip(result[1][1],d)))


def test_created_native_topology_has_fixed_topology_derivatives(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,full=smooth_args()
    args=tuple(a.requires_grad_() for a in geometry(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    fn=lambda adjacency,*a:public(q,r,dom,adjacency,props,a)
    y=fn(None,*args);expected=fn(full,*args)
    for a,b in zip(y,expected):close(a,b)
    bars=tuple(torch.ones_like(a) for a in y)
    for a,b in zip(torch.autograd.grad(y,args,bars),torch.autograd.grad(expected,args,bars)):close(a,b)
    d=tuple(torch.full_like(a,.02) for a in args)
    for a,b in zip(torch.func.jvp(lambda *a:fn(None,*a),args,d)[1],
                   torch.func.jvp(lambda *a:fn(full,*a),args,d)[1]):close(a,b)

    batch=tuple(torch.stack((a,a.detach().clone())) for a in args)
    with torch.no_grad():batch[2][1].mul_(.3)
    actual=torch.vmap(lambda *a:fn(None,*a))(*batch)
    expected=[fn(None,*(a[i] for a in batch)) for i in range(2)]
    for a,b in zip(actual,zip(*expected)):close(a,torch.stack(b))
    assert all(a.shape==(0,3) for a in torch.vmap(lambda *a:fn(None,*a))(*(a[:0] for a in batch)))
