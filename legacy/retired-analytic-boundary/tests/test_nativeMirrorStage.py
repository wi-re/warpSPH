"""Complete local mirror stage and coverage status; tiny fixtures omit video."""
import os
import pytest
import torch
from warpSPH.modules.analyticBoundary.mirrorStage import mirrorStage

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def continuous(k,B):return k<6 or 8<=k<8+B


def inputs(N,B,D,dtype,case='ordinary'):
    i=torch.arange(N,device=DEVICE,dtype=dtype);a=torch.arange(D,device=DEVICE,dtype=dtype);b=torch.arange(B,device=DEVICE,dtype=dtype)
    v=.1*torch.sin(.13*i[:,None]+.4*a);W=(.03*torch.cos(.11*i[None,:,None]+.3*a+.2*b[:,None,None])).contiguous()
    L=(.1+.03*torch.sin(.17*i[None]+.4*b[:,None])).contiguous();rho=1+.02*torch.sin(.2*i)
    n=torch.cos(.19*i[None,:,None]+.6*a+.3*b[:,None,None]);n=(n/n.norm(dim=-1,keepdim=True)).contiguous()
    p=torch.arange(B,device=DEVICE,dtype=torch.int32)%3;policy=torch.where(p==0,1,torch.where(p==1,0,2)).to(torch.int32)
    covered=torch.ones((B,N),device=DEVICE,dtype=torch.bool);kinds=(torch.arange(N,device=DEVICE,dtype=torch.int32)%7==0).to(torch.int32)
    coef=v.new_tensor(-.3);scale=v.new_tensor(.4)
    if case=='all_free':policy.fill_(1)
    if case=='zero':L.zero_();covered.zero_()
    if case=='uncovered' and B and N:policy[0]=1;covered[0,0]=False
    if case=='underflow':
        L.fill_(1e-30 if dtype==torch.float32 else 1e-200);scale.fill_(1e-20 if dtype==torch.float32 else 1e-200);covered.zero_();policy.fill_(1)
    if case=='separating':v.fill_(.1);W.zero_();n.zero_();n[:,:,0]=1;policy.fill_(1)
    if case=='tie':v.zero_();W.zero_();policy.fill_(1)
    values=(v,W,L,rho,coef,scale,kinds,policy,*n.unbind(0),*covered.unbind(0))
    return tuple(z.detach().requires_grad_(continuous(k,B)) for k,z in enumerate(values))


def evaluate(v,backend,approach=False,threads=128):
    B=len(v[1]);return mirrorStage(*v[:8],v[8:8+B],v[8+B:],backend=backend,approachOnly=approach,threads=threads)


def directions(v):
    B=len(v[1]);return tuple(.03*torch.cos(torch.arange(z.numel(),device=z.device,dtype=z.dtype)*.31).reshape(z.shape)*(z.abs()+.01) if continuous(k,B) else None for k,z in enumerate(v))


def jvp(v,ds,backend,approach=False,threads=128):
    with torch.autograd.forward_ad.dual_level():
        dual=[z if d is None else torch.autograd.forward_ad.make_dual(z,d) for z,d in zip(v,ds)]
        out=evaluate(dual,backend,approach,threads);unpacked=[torch.autograd.forward_ad.unpack_dual(z) for z in out]
    return tuple(z.primal for z in unpacked),tuple(torch.zeros_like(z.primal) if z.tangent is None else z.tangent for z in unpacked[:2])


def close(a,b,dtype,gradient=False):
    if a.dtype==torch.bool:torch.testing.assert_close(a,b,rtol=0,atol=0);return
    atol,rtol=((4e-6,4e-5) if gradient else (6e-8,2e-6)) if dtype==torch.float32 else (2e-16,3e-14)
    torch.testing.assert_close(a.double(),b.double(),atol=atol,rtol=rtol)


def weights(out):
    return tuple((.7+.3*torch.cos(torch.arange(z.numel(),device=z.device,dtype=z.dtype)*.21)).reshape(z.shape)/max(z.numel(),1) for z in out[:2])


def grads(out,v,bars):
    leaves=[z for k,z in enumerate(v) if continuous(k,len(v[1]))];outputs=[];cotangents=[]
    for z,b in zip(out[:2],bars):
        if z.requires_grad and b is not None:outputs.append(z);cotangents.append(b)
    gs=torch.autograd.grad(outputs,leaves,cotangents,retain_graph=True,allow_unused=True) if outputs else (None,)*len(leaves)
    return tuple(torch.zeros_like(z) if g is None else g for g,z in zip(gs,leaves))


@pytest.mark.parametrize('backend',['torch','native'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
@pytest.mark.parametrize('approach',[False,True])
@pytest.mark.parametrize('N,B,case',[(0,2,'ordinary'),(17,0,'ordinary'),(7,1,'ordinary'),(960,2,'ordinary'),(4097,3,'ordinary'),(7,65,'all_free'),(33,3,'zero'),(17,3,'uncovered'),(17,3,'underflow'),(17,3,'separating')])
def test_products(backend,dtype,D,approach,N,B,case):
    if backend=='native' and not DEVICE.startswith('cuda'):pytest.skip('CUDA native operator')
    v=inputs(N,B,D,dtype,case);ds=directions(v);out=evaluate(v,backend,approach);ref=evaluate(v,'torch',approach)
    for x,y in zip(out,ref):close(x,y,dtype)
    p,t=jvp(v,ds,backend,approach);_,rt=jvp(v,ds,'torch',approach)
    for x,y in zip(p,out):close(x,y,dtype)
    for x,y in zip(t,rt):close(x,y,dtype,True)
    bars=weights(out);g=grads(out,v,bars);rg=grads(ref,v,bars)
    for x,y in zip(g,rg):close(x,y,dtype,True)
    active=[k for k in range(len(v)) if continuous(k,B)]
    lhs=sum((a.double()*ds[k].double()).sum() for a,k in zip(g,active));rhs=sum((a.double()*b.double()).sum() for a,b in zip(t,bars));close(lhs,rhs,dtype,True)
    if case!='underflow':
        wide=tuple(z.detach().double() if continuous(k,B) else z for k,z in enumerate(v));eps=1e-5
        plus=tuple(z+eps*ds[k].double() if ds[k] is not None else z for k,z in enumerate(wide));minus=tuple(z-eps*ds[k].double() if ds[k] is not None else z for k,z in enumerate(wide))
        fd=tuple((a-b)/(2*eps) for a,b in zip(evaluate(plus,'torch',approach)[:2],evaluate(minus,'torch',approach)[:2]))
        for x,y in zip(t,fd):torch.testing.assert_close(x.double(),y,atol=6e-8 if dtype==torch.float32 else 2e-11,rtol=2e-6 if dtype==torch.float32 else 2e-8)
    saved=tuple(z.detach().clone() for z in out);changed=list(v)
    for k in [0,1,2,*range(8,8+B)]:changed[k]=v[k]+.001
    for k in range(8+B,len(v)):changed[k]=~v[k]
    for x,y in zip(evaluate(changed,backend,approach),evaluate(changed,'torch',approach)):close(x,y,dtype)
    for x,y in zip(out,saved):torch.testing.assert_close(x,y,rtol=0,atol=0)
    for x,y in zip(grads(out,v,bars),g):torch.testing.assert_close(x,y,rtol=0,atol=0)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_individual_slots_strides_and_ties(dtype,D):
    values=inputs(17,3,D,dtype,'tie');v=[]
    for z in values:
        if z.ndim==0:v.append(z.detach().clone().requires_grad_(z.is_floating_point()));continue
        shape=(2*z.shape[0],2*z.shape[1],D) if z.ndim==3 else (2*z.shape[0],*z.shape[1:])
        store=z.new_empty(shape);view=store[::2,::2] if z.ndim==3 else store[::2]
        with torch.no_grad():view.copy_(z)
        v.append(view.detach().requires_grad_(z.is_floating_point()))
    # Same wider row stride as the normal slice of a distance output.
    store=v[0].new_empty((17,D+1));store[:,1:]=v[8];v[8]=store[:,1:].detach().requires_grad_()
    ds=directions(v);bars=tuple(z.new_tensor(1.).expand(z.shape) for z in evaluate(v,'native')[:2])
    for k in [j for j in range(len(v)) if continuous(j,3)]:
        selected=tuple(ds[j] if j==k else None for j in range(len(v)))
        for x,y in zip(jvp(v,selected,'native',True)[1],jvp(v,selected,'torch',True)[1]):close(x,y,dtype,True)
        isolated=tuple(z.detach().requires_grad_(j==k) for j,z in enumerate(v))
        for which in [0,1,2]:
            use=bars if which==2 else tuple(b if j==which else None for j,b in enumerate(bars))
            outputs=[evaluate(isolated,name,True) for name in ('native','torch')]
            gs=[torch.autograd.grad([z for z,b in zip(o[:2],use) if b is not None],isolated[k],[b for b in use if b is not None],retain_graph=True)[0] for o in outputs]
            close(gs[0],gs[1],dtype,True)
    # Request sparse masks and independently absent cotangents on ordinary data.
    v=inputs(257,3,D,dtype);bars=weights(evaluate(v,'native'))
    for k in [j for j in range(len(v)) if continuous(j,3)]:
        isolated=tuple(z.detach().requires_grad_(j==k) for j,z in enumerate(v));o=evaluate(isolated,'native');r=evaluate(isolated,'torch')
        for use in [(bars[0],None),(None,bars[1]),bars]:
            a=torch.autograd.grad([z for z,b in zip(o[:2],use) if b is not None],isolated[k],[b for b in use if b is not None],retain_graph=True)[0]
            b=torch.autograd.grad([z for z,b in zip(r[:2],use) if b is not None],isolated[k],[b for b in use if b is not None],retain_graph=True)[0];close(a,b,dtype,True)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_capture_replay_versions_and_first_order(dtype,D,capture_without_device_gc):
    v=tuple(z.detach() for z in inputs(960,3,D,dtype));ds=directions(v);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate(v,'native');jvp(v,ds,'native')
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=evaluate(v,'native');_,t=jvp(v,ds,'native')
    for repeat in range(2):
        for k in [0,1,2,3,4,5,8,9,10]:v[k].add_(.001)
        v[6].copy_(1-v[6]);v[7].bitwise_xor_(1)
        for k in range(11,14):v[k].logical_not_()
        graph.replay()
        for x,y in zip(out,evaluate(v,'torch')):close(x,y,dtype)
        for x,y in zip(t,jvp(v,ds,'torch')[1]):close(x,y,dtype,True)
    with torch.cuda.stream(stream):
        leaves=list(inputs(4097,3,D,dtype));bars=weights(evaluate(leaves,'native'))
        def reverse():return torch.autograd.grad(evaluate(leaves,'native')[:2],[z for k,z in enumerate(leaves) if continuous(k,3)],bars)
        for _ in range(3):reverse()
    torch.cuda.current_stream().wait_stream(stream);rgraph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(rgraph,stream=stream):captured=reverse()
    with torch.no_grad():
        for k in [0,1,2,3,4,5,8,9,10]:leaves[k].add_(.001)
        leaves[7].bitwise_xor_(1)
    rgraph.replay()
    for x,y in zip(captured,grads(evaluate(leaves,'torch'),leaves,bars)):close(x,y,dtype,True)
    for k in range(14):
        leaf=list(inputs(7,3,D,dtype));o=evaluate(leaf,'native')
        with torch.no_grad():leaf[k].copy_(leaf[k])
        with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(o[0].sum(),leaf[0])
    _,t=jvp(leaves,directions(leaves),'native')
    with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(t[0].sum(),leaves[0])


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('threads',[32,64,256])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_block_sizes(threads,dtype,D):
    v=inputs(257,3,D,dtype);ds=directions(v);out=evaluate(v,'native',True,threads);ref=evaluate(v,'torch',True)
    for x,y in zip(out,ref):close(x,y,dtype)
    for x,y in zip(grads(out,v,weights(out)),grads(ref,v,weights(ref))):close(x,y,dtype,True)
    for x,y in zip(jvp(v,ds,'native',True,threads)[1],jvp(v,ds,'torch',True)[1]):close(x,y,dtype,True)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
def test_metadata():
    v=list(inputs(7,2,2,torch.float32))
    with pytest.raises(RuntimeError,match='dtype/device'):evaluate([z.double() if k==2 else z for k,z in enumerate(v)],'native')
    with pytest.raises(RuntimeError,match='block size'):evaluate(v,'native',threads=17)
    with pytest.raises(RuntimeError,match='normal/coverage'):evaluate([z[:,:1] if k==8 else z for k,z in enumerate(v)],'native')


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native owner and deferred coverage')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_owner_coverage_and_deferred_rejection(monkeypatch,dtype,capture_without_device_gc):
    from types import SimpleNamespace as NS
    from warpSPHCore import KernelFunctions
    from warpSPH.configurations.region import BCType
    from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
    from warpSPH.utils.stepDecisions import collectStepDecisions
    from warpSPH import native as frontend
    values=inputs(17,2,2,dtype,'all_free')
    v,W,L,rho,_,_,kinds,_,*_=values
    v,W,L,rho=(z.detach() for z in (v,W,L,rho))
    normals=[z.detach() for z in values[8:10]];covered=[z.detach() for z in values[10:]]
    bodies=[NS(kind=BCType.freeSlip),NS(kind=BCType.freeSlip)]
    provider=NS(rigidBodies=bodies,signed_distance=lambda x,body:(None,normals[body],covered[body]))
    state=NS(velocities=v,densities=rho,kinds=kinds,positions=v.clone())
    wall=NS(support=v.new_tensor(.4),wm=v.new_tensor(.8),agg=NS(out={'lap':L}),kin=NS(velocity=W))
    cfg=NS(boundaryProvider=provider,rigidBodies=bodies,fluid=NS(restDensity=1.),
           diffusionParams=NS(approachOnly=True,inviscid=False,viscidNu=.01))
    config=NS(kernel=KernelFunctions.Wendland2)
    def call():return computeWallViscosity(state,config,cfg,wall,returnParts=True)
    def reference():
        with monkeypatch.context() as patch:
            patch.setattr(frontend,'backend',lambda:'torch')
            return call()
    for a,b in zip(call(),reference()):close(a,b,dtype)
    covered[0][0]=False
    # Coverage is required even for a nonfluid row; the acceleration mask does
    # not erase an invalid geometry channel. A zero raw channel needs no normal.
    message='Free-slip viscosity requires a covered analytic surface normal'
    with pytest.raises(ValueError,match=message):call()
    saved=L[0,0].clone();L[0,0]=0
    call();L[0,0]=saved;covered[0].fill_(True)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):call()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with collectStepDecisions() as decisions:
        with torch.cuda.graph(graph):captured=call()
    assert len(decisions)==1,'One status for the complete viscosity evaluation'
    decision=decisions[0]
    for valid in [True,False,True]:
        v.add_(.001);W.add_(.002);rho.add_(.001);L.add_(.001)
        wall.support.add_(.001);wall.wm.add_(.001);normals[0].add_(.001)
        covered[1][3]=valid;graph.replay()
        host=decision.values.reshape(-1).cpu().tolist()
        if valid:
            assert decision.redo(host) is False
            decision.apply(host,None)
            for a,b in zip(captured,reference()):close(a,b,dtype)
        else:
            with pytest.raises(ValueError,match=message):decision.redo(host)
    # Nested eager collectors restore the outer collector and do not perform
    # an eager host read merely because no graph is currently capturing.
    with collectStepDecisions() as outer:
        call()
        with collectStepDecisions() as inner:call()
        call()
    assert len(outer)==2 and len(inner)==1
    from warpSPH.utils import cudaGraph
    with monkeypatch.context() as patch:
        patch.setattr(cudaGraph,'_OUTER_CAPTURE',[True])
        with collectStepDecisions():
            with pytest.raises(RuntimeError,match='Whole-step analytic free-slip replay is not qualified'):call()
