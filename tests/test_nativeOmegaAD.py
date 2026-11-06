"""Grad-h omega VJP/JVP: reference parity and independent radial calculus."""
from dataclasses import replace
import os
import pytest
import torch
import warpSPHCore as sph
from warpSPH.modules.adaptiveSupport.wp_omega import computeOmegaWarp
from test_nativeSupportOperators import fixture,SUPPORTS
from test_nativeOwenMomentsAD import smooth_args,close,DEVICE,DTYPE,TOL


def inputs(q,r,dom):
    return (q.positions,r.positions,q.supports,r.supports,r.masses,q.densities,dom.min,dom.max)


def public(q,r,dom,adj,props,args):
    q=replace(q,positions=args[0],supports=args[2],densities=args[5])
    r=replace(r,positions=args[1],supports=args[3],masses=args[4])
    dom=replace(dom,min=args[6],max=args[7])
    return computeOmegaWarp(q,props,dom,adjacency=adj,referenceParticles=r)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('support',SUPPORTS)
def test_omega_geometry_mass_density_domain_vjp_jvp(monkeypatch,dim,support):
    q,r,dom,adj=fixture(dim)
    args=tuple(t.requires_grad_() for t in inputs(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=support,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    bar=torch.linspace(.2,.9,len(q.supports),device=DEVICE,dtype=DTYPE)
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=public(q,r,dom,adj,props,args)
        result.append((y,torch.autograd.grad(y,args,bar)))
    close(result[1][0],result[0][0])
    for a,b in zip(result[1][1],result[0][1]):close(a,b)
    d=tuple(torch.full_like(a,.01*(i+1)) for i,a in enumerate(args))
    fn=lambda *a:public(q,r,dom,adj,props,a)
    jvp=torch.func.jvp(fn,args,d)[1]
    close((jvp*bar).sum(),sum((a*b).sum() for a,b in zip(result[1][1],d)))
    with torch.autograd.forward_ad.dual_level():
        dual=tuple(torch.autograd.forward_ad.make_dual(a,b) for a,b in zip(args,d))
        close(torch.autograd.forward_ad.unpack_dual(fn(*dual)).tangent,jvp)


@pytest.mark.parametrize('kernel',list(sph.KernelFunctions))
def test_omega_all_kernel_reverse_parity(monkeypatch,kernel):
    q,r,dom,adj=fixture(2);r.positions[0]=q.positions[0]+.07
    args=tuple(a.requires_grad_() for a in inputs(q,r,dom))
    props=sph.OperationProperties(kernel=kernel,supportMode=sph.SupportScheme.KernelMeanSymmetric,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=public(q,r,dom,adj,props,args)
        result.append(torch.autograd.grad(y,args,torch.full_like(y,.7)))
    for a,b in zip(result[1],result[0]):close(a,b)


def oracle(args,dim):
    qx,rx,qh,rh,mass,rho,lo,hi=args
    delta=qx[:,None]-rx[None]
    length=hi-lo;delta=delta-length*torch.floor((delta+length/2)/length)
    radius=delta.square().sum(-1).sqrt();h=qh[:,None];x=radius/h
    exponent=3 if dim==1 else 4;z=(1-x).clamp_min(0)
    C=(1.25,7/torch.pi,21/(2*torch.pi))[dim-1]
    value=z.pow(exponent)*(1+exponent*x)
    derivative=-exponent*(exponent+1)*x*z.pow(exponent-1)
    dh=-C/h.pow(dim+1)*(dim*value+x*derivative)
    return 1-(-h/(rho[:,None]*dim)*mass[None]*dh).sum(1)


@pytest.mark.parametrize('dim',[1,2,3])
def test_omega_independent_equations_finite_difference_and_gradcheck(monkeypatch,dim):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args(dim)
    args=tuple(a.requires_grad_() for a in inputs(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    fn=lambda *a:public(q,r,dom,adj,props,a)
    y=fn(*args);expected=oracle(args,dim);close(y,expected)
    bar=torch.linspace(.2,.9,len(q.supports),device=DEVICE,dtype=DTYPE)
    for a,b in zip(torch.autograd.grad(y,args,bar),torch.autograd.grad(expected,args,bar,allow_unused=True,materialize_grads=True)):close(a,b)
    d=tuple(torch.linspace(.01,.03,a.numel(),device=DEVICE,dtype=DTYPE).reshape_as(a) for a in args)
    jvp=torch.func.jvp(fn,args,d)[1];close(jvp,torch.func.jvp(lambda *a:oracle(a,dim),args,d)[1])
    eps=2e-3 if DTYPE==torch.float32 else 1e-5
    plus=fn(*(a+eps*b for a,b in zip(args,d)));minus=fn(*(a-eps*b for a,b in zip(args,d)))
    torch.testing.assert_close(jvp,(plus-minus)/(2*eps),rtol=2e-2 if DTYPE==torch.float32 else 2e-6,atol=2e-3 if DTYPE==torch.float32 else 2e-8)
    if DTYPE==torch.float64:assert torch.autograd.gradcheck(fn,args,check_forward_ad=True)


@pytest.mark.parametrize('direction',[sph.OperationDirection.AllToAll,sph.OperationDirection.FluidToFluid])
@pytest.mark.parametrize('calibrated',[False,True])
def test_omega_masks_and_calibrated_kernel_mean_support(monkeypatch,direction,calibrated):
    q,r,dom,adj=fixture(2)
    # Equal supports exercise the reference max tie; KernelMean omega does
    # not average dW/dh, whereas SuperSymmetric omega does.
    q.supports.fill_(.63);r.supports.fill_(.63)
    args=tuple(a.requires_grad_() for a in inputs(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.B8,supportMode=sph.SupportScheme.KernelMeanSymmetric,
        operationMode=direction,calibrateNormalization=calibrated,n_h=3.)
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=public(q,r,dom,adj,props,args)
        result.append(torch.autograd.grad(y,args,torch.ones_like(y)))
    for a,b in zip(result[1],result[0]):close(a,b)


@pytest.mark.parametrize('borrowed',[False,True])
def test_omega_deterministic_owned_storage_and_mutation(monkeypatch,borrowed):
    from test_nativeBorrowedGrid import fixture as grid_fixture
    q,r,dom,props,slots,grid,full=grid_fixture(2,.9)
    adj=grid if borrowed else full;args=tuple(a.requires_grad_() for a in inputs(q,r,dom))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    previous=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        y=public(q,r,dom,adj,props,args);bar=torch.ones_like(y)
        first=torch.autograd.grad(y,args,bar)
        second=torch.autograd.grad(public(q,r,dom,adj,props,args),args,bar)
        for a,b in zip(first,second):torch.testing.assert_close(a,b,rtol=0,atol=0)
    finally:torch.use_deterministic_algorithms(previous)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp')
    expected=torch.autograd.grad(public(q,r,dom,adj,props,args),args,bar)
    for a,b in zip(first,expected):close(a,b)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    y=public(q,r,dom,adj,props,args)
    if borrowed:grid.sortIndex[0]=grid.sortIndex[0]
    else:full.numNeighbors[0]=0
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(y,args,bar)


@pytest.mark.parametrize('empty',['queries','references','rows'])
def test_omega_empty_queries_references_and_rows(monkeypatch,empty):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args()
    if empty=='queries':
        q=replace(q,**{k:getattr(q,k)[:0] for k in ('positions','supports','masses','densities','kinds')})
        adj=replace(adj,numRows=0,numNeighbors=adj.numNeighbors[:0],edgeOffsets=adj.edgeOffsets[:0])
    elif empty=='references':
        r=replace(r,**{k:getattr(r,k)[:0] for k in ('positions','supports','masses','densities','kinds')})
        adj=replace(adj,numCols=0,numNeighbors=torch.zeros_like(adj.numNeighbors),paddedJ=adj.paddedJ[:0],edgeOffsets=torch.zeros_like(adj.edgeOffsets))
    else:adj=replace(adj,numNeighbors=torch.zeros_like(adj.numNeighbors))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,operationMode=sph.OperationDirection.TrueAllToToAll)
    args=tuple(t.requires_grad_() for t in inputs(q,r,dom));fn=lambda *a:public(q,r,dom,adj,props,a)
    y=fn(*args);torch.testing.assert_close(y,torch.ones_like(y))
    assert all(torch.count_nonzero(a)==0 for a in torch.autograd.grad(y,args,torch.ones_like(y)))
    assert torch.count_nonzero(torch.func.jvp(fn,args,tuple(torch.ones_like(a) for a in args))[1])==0


def test_omega_auto_topology_batched_transforms_and_reference_limits(monkeypatch):
    q,r,dom,full=smooth_args();args=tuple(a.requires_grad_() for a in inputs(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    fn=lambda adj,*a:public(q,r,dom,adj,props,a)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    for transform in (torch.func.jacrev,torch.func.jacfwd):
        for a,b in zip(transform(lambda *a:fn(None,*a),argnums=(0,2))(*args),transform(lambda *a:oracle(a,2),argnums=(0,2))(*args)):close(a,b)
    batch=tuple(torch.stack((a,a.detach().clone())) for a in args)
    with torch.no_grad():batch[2][1].mul_(.3)
    close(torch.vmap(lambda *a:fn(None,*a))(*batch),torch.stack([fn(None,*(a[i] for a in batch)) for i in range(2)]))
    assert torch.vmap(lambda *a:fn(None,*a))(*(a[:0] for a in batch)).shape==(0,3)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp')
    y=fn(full,*args)
    grads=torch.autograd.grad(y,args,torch.ones_like(y),create_graph=True)
    assert not any(a.requires_grad for a in grads)
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(args[0],torch.ones_like(args[0]))
        with pytest.raises(NotImplementedError,match='no JVPSpec'):fn(full,dual,*args[1:])
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    y=fn(full,*args);grads=torch.autograd.grad(y,args,torch.ones_like(y),create_graph=True)
    with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(sum(a.sum() for a in grads),args)



def test_moment_max_support_tie_uses_the_reference_right_branch(monkeypatch):
    from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
    q,r,dom,adj=fixture(2)
    q.supports.fill_(.63);r.supports.fill_(.63)
    q.supports.requires_grad_();r.supports.requires_grad_()
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.PartialSymmetric,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=computePsi0Warp(q,props,dom,adjacency=adj,referenceParticles=r)
        result.append(torch.autograd.grad(y,(q.supports,r.supports),tuple(torch.ones_like(a) for a in y)))
    for a,b in zip(result[1],result[0]):close(a,b)


@pytest.mark.parametrize('offset_dtype',[torch.int32,torch.int64])
@pytest.mark.parametrize('index_dtype',[torch.int32,torch.int64])
def test_omega_address_widths_and_noncontiguous_fields(monkeypatch,offset_dtype,index_dtype):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args()
    args=tuple(torch.stack((a,a),-1)[...,0].requires_grad_() for a in inputs(q,r,dom))
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    y=public(q,r,dom,adj,props,args);bar=torch.ones_like(y)
    expected=torch.autograd.grad(y,args,bar)
    wide=replace(adj,paddedJ=adj.paddedJ.to(index_dtype),edgeOffsets=adj.edgeOffsets.to(offset_dtype))
    actual=torch.autograd.grad(public(q,r,dom,wide,props,args),args,bar)
    for a,b in zip(actual,expected):close(a,b)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA caller stream and graph')
@pytest.mark.parametrize('borrowed',[False,True])
def test_omega_native_dispatch_stream_and_graph_replay(monkeypatch,borrowed, capture_without_device_gc):
    import warp as wp
    import importlib
    from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots,buildFixed
    module=importlib.import_module('warpSPH.modules.adaptiveSupport.native.nt_support_ad')
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    q,r,dom,adj=smooth_args()
    if borrowed:
        slots=makeHashMapSlots(len(r.supports),dom,1.5,device=DEVICE,dtype=DTYPE,hashMapLength=1)
        slots.positions.copy_(r.positions);slots.supports.copy_(r.supports);adj=buildFixed(slots)
    args=tuple(a.requires_grad_() for a in inputs(q,r,dom));d=tuple(torch.full_like(a,.02) for a in args)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,supportMode=sph.SupportScheme.Gather,
        operationMode=sph.OperationDirection.TrueAllToToAll)
    fn=lambda *a:public(q,r,dom,adj,props,a)
    extension=module.build();calls=[]
    class Recording:
        def __getattr__(self,name):
            def invoke(*a,**k):
                calls.append((name,a[6] if name=='support_moment_product' else None))
                return getattr(extension,name)(*a,**k)
            return invoke
    monkeypatch.setattr(module,'build',lambda:Recording())
    monkeypatch.setattr(wp,'launch',lambda *a,**k:pytest.fail('Warp launch during native omega AD'))
    def products():
        y=fn(*args)
        return y,torch.autograd.grad(y,args,torch.ones_like(y)),torch.func.jvp(fn,args,d)[1]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):products()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):result=products()
        for shift in (.002,-.003):
            with torch.no_grad():args[0].add_(shift)
            graph.replay();expected=oracle(args,2);close(result[0],expected)
            for a,b in zip(result[1],torch.autograd.grad(expected,args,torch.ones_like(expected),allow_unused=True,materialize_grads=True)):close(a,b)
            close(result[2],torch.func.jvp(lambda *a:oracle(a,2),args,d)[1])
    torch.cuda.current_stream().wait_stream(stream)
    assert {False,True}<={flag for name,flag in calls if name=='support_moment_product'}


def test_full_monaghan_newton_support_solve_vjp_and_jvp(monkeypatch):
    from types import SimpleNamespace
    from warpSPH.configurations import CRKSPHConfig
    from warpSPH.modules.adaptiveSupport.optimalSupportMonaghan import evaluateOptimalSupportMonaghan
    q,_,dom,adj=smooth_args();q=replace(q,supports=q.supports*.3)
    n=len(q.supports)
    adj=replace(adj,numRows=n,numCols=n,numEdges=n*n,paddedJ=adj.paddedJ.new_tensor(list(range(n))*n),
        edgeOffsets=torch.arange(n,device=DEVICE,dtype=adj.edgeOffsets.dtype)*n,numNeighbors=adj.numNeighbors.new_full((n,),n))
    args=tuple(a.requires_grad_() for a in (q.positions,q.supports,q.masses))
    config=SimpleNamespace(kernel=sph.KernelFunctions.Wendland2,domain=dom,dim=2,targetNeighbors=8.,verletScale=1.4)
    scheme=CRKSPHConfig(adaptiveSupportIterations=2,adaptiveSupportThreshold=0.)
    # A complete dense CSR covers every Newton iterate; this isolates the real
    # Newton/density/omega integration from discrete list-refresh decisions.
    def fixed_list(*a,**k):return adj
    def fn(*a):
        state=replace(q,positions=a[0],supports=a[1],masses=a[2])
        return evaluateOptimalSupportMonaghan(state,config,scheme,supportScheme=sph.SupportScheme.Gather,
            adjacency=adj,computeDensity=False,listBuilder=fixed_list)[1]
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=fn(*args);result.append((y,torch.autograd.grad(y,args,torch.ones_like(y))))
    close(result[1][0],result[0][0])
    for a,b in zip(result[1][1],result[0][1]):close(a,b)
    d=tuple(torch.full_like(a,.01) for a in args)
    with torch.autograd.forward_ad.dual_level():
        dual=tuple(torch.autograd.forward_ad.make_dual(a,b) for a,b in zip(args,d))
        tangent=torch.autograd.forward_ad.unpack_dual(fn(*dual)).tangent
    close(tangent.sum(),sum((a*b).sum() for a,b in zip(result[1][1],d)))



@pytest.mark.parametrize('kind',['omega','moments'])
def test_unused_particle_and_correction_fields_keep_zero_gradients(monkeypatch,kind):
    from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
    q,r,dom,adj=smooth_args()
    q=replace(q,masses=q.masses.clone().requires_grad_())
    volume=torch.ones_like(q.masses,requires_grad=True)
    props=sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2)
    fn=computeOmegaWarp if kind=='omega' else computePsi0Warp
    result=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        y=fn(q,props,dom,queryVolumes=volume,adjacency=adj,referenceParticles=r)
        outputs=y if isinstance(y,tuple) else (y,)
        result.append(torch.autograd.grad(outputs,(q.masses,volume),tuple(torch.ones_like(a) for a in outputs)))
    for a,b in zip(result[1],result[0]):
        close(a,b);assert torch.count_nonzero(a)==0
    with torch.autograd.forward_ad.dual_level():
        mass=torch.autograd.forward_ad.make_dual(q.masses,torch.ones_like(q.masses))
        volumes=torch.autograd.forward_ad.make_dual(volume,torch.ones_like(volume))
        y=fn(replace(q,masses=mass),props,dom,queryVolumes=volumes,adjacency=adj,referenceParticles=r)
        for value in (y if isinstance(y,tuple) else (y,)):
            assert torch.count_nonzero(torch.autograd.forward_ad.unpack_dual(value).tangent)==0
