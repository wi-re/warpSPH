"""Wall continuity first-order contracts; tiny algebraic fixtures omit video."""
import os
import pytest
import torch
from warpSPH.modules.analyticBoundary.continuity import continuity

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def inputs(N,B,D,dtype,case='ordinary'):
    i=torch.arange(N,device=DEVICE,dtype=dtype);axis=torch.arange(D,device=DEVICE,dtype=dtype);b=torch.arange(B,device=DEVICE,dtype=dtype)
    G=(.2*torch.cos(.17*i[None,:,None]+.4*axis+.3*b[:,None,None])).contiguous()
    W=(.03*torch.sin(.11*i[None,:,None]+.7*axis+.4*b[:,None,None])).contiguous()
    rho=1+.02*torch.cos(.09*i);v=.13*torch.sin(.07*i[:,None]+.6*axis)
    pinned=torch.arange(B,device=DEVICE)%3==1
    if case=='zero':G.zero_()
    if case=='pinned':pinned.fill_(True)
    if case=='tiny':G.fill_(1e-25 if dtype==torch.float32 else 1e-200)
    if case=='galilean':W=v[None].expand(B,N,D).clone();pinned.zero_()
    return tuple(z.detach().requires_grad_(k<4) for k,z in enumerate((G,W,rho,v,pinned)))


def directions(values):
    return tuple(.03*torch.cos(torch.arange(z.numel(),device=z.device,dtype=z.dtype)*.31).reshape(z.shape)*(z.abs()+.01) if k<4 else None for k,z in enumerate(values))


def evaluate(v,backend):return continuity(*v,backend=backend)


def jvp(v,ds,backend):
    with torch.autograd.forward_ad.dual_level():
        dual=[z if d is None else torch.autograd.forward_ad.make_dual(z,d) for z,d in zip(v,ds)]
        p,t=torch.autograd.forward_ad.unpack_dual(evaluate(dual,backend))
    return p,torch.zeros_like(p) if t is None else t


def close(a,b,dtype,gradient=False):
    atol,rtol=((4e-6,4e-5) if gradient else (6e-8,2e-6)) if dtype==torch.float32 else (2e-16,3e-14)
    torch.testing.assert_close(a.double(),b.double(),atol=atol,rtol=rtol)


def grads(out,v,w):
    if not out.requires_grad:return tuple(torch.zeros_like(z) for z in v[:4])
    g=torch.autograd.grad(out,v[:4],w,allow_unused=True,retain_graph=True)
    return tuple(torch.zeros_like(z) if a is None else a for a,z in zip(g,v[:4]))


@pytest.mark.parametrize('backend',['torch','native'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
@pytest.mark.parametrize('N,B,case',[(0,2,'ordinary'),(17,0,'ordinary'),(7,1,'ordinary'),(960,2,'ordinary'),(4097,8,'ordinary'),(129,3,'pinned'),(33,2,'zero'),(33,2,'tiny'),(17,2,'galilean')])
def test_products(backend,dtype,D,N,B,case):
    if backend=='native' and not DEVICE.startswith('cuda'):pytest.skip('CUDA native operator')
    v=inputs(N,B,D,dtype,case);ds=directions(v)
    out=evaluate(v,backend);ref=evaluate(v,'torch');close(out,ref,dtype)
    p,t=jvp(v,ds,backend);_,rt=jvp(v,ds,'torch');close(p,out,dtype);close(t,rt,dtype,True)
    w=torch.cos(torch.arange(N,device=DEVICE,dtype=dtype));g=grads(out,v,w);rg=grads(ref,v,w)
    for a,b in zip(g,rg):close(a,b,dtype,True)
    lhs=sum((a.double()*d.double()).sum() for a,d in zip(g,ds[:4]));rhs=(w.double()*t.double()).sum();close(lhs,rhs,dtype,True)
    # FP64 zero/tiny norm cases exercise the existing finite-precision guard,
    # not a feasibility test. A finite difference crossing that guard is not
    # the selected-branch derivative. Ordinary cases carry the independent FD.
    if not(dtype==torch.float64 and case in ('zero','tiny')):
        wide=tuple(z.detach().double() if k<4 else z for k,z in enumerate(v));eps=1e-5
        plus=tuple(z+eps*ds[k].double() if k<4 else z for k,z in enumerate(wide))
        minus=tuple(z-eps*ds[k].double() if k<4 else z for k,z in enumerate(wide))
        fd=(evaluate(plus,'torch')-evaluate(minus,'torch'))/(2*eps)
        torch.testing.assert_close(t.double(),fd,atol=6e-8 if dtype==torch.float32 else 2e-11,rtol=2e-6 if dtype==torch.float32 else 2e-8)
    saved=out.detach().clone();changed=list(v)
    for k in (0,1,2,3):changed[k]=v[k]+.001*(k+1)
    changed[4]=~v[4];close(evaluate(changed,backend),evaluate(changed,'torch'),dtype)
    torch.testing.assert_close(out,saved,rtol=0,atol=0)
    for a,b in zip(grads(out,v,w),g):torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_individual_slots_and_strides(dtype,D):
    values=inputs(17,3,D,dtype);v=[]
    for z in values:
        shape=(2*z.shape[0],2*z.shape[1],D) if z.ndim==3 else (2*z.shape[0],*z.shape[1:])
        storage=z.new_empty(shape);view=storage[::2,::2] if z.ndim==3 else storage[::2]
        with torch.no_grad():view.copy_(z)
        v.append(view.detach().requires_grad_(z.is_floating_point()))
    ds=directions(v);w=v[2].new_tensor(1.).expand(v[2].shape)
    for k in range(4):
        selected=tuple(ds[j] if j==k else None for j in range(5))
        close(jvp(v,selected,'native')[1],jvp(v,selected,'torch')[1],dtype,True)
        isolated=tuple(z.detach().requires_grad_(j==k) for j,z in enumerate(v))
        close(torch.autograd.grad(evaluate(isolated,'native'),isolated[k],w)[0],torch.autograd.grad(evaluate(isolated,'torch'),isolated[k],w)[0],dtype,True)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_capture_replay_versions_and_first_order(dtype,D,capture_without_device_gc):
    v=tuple(z.detach() for z in inputs(960,3,D,dtype));ds=directions(v)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate(v,'native');jvp(v,ds,'native')
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=evaluate(v,'native');_,t=jvp(v,ds,'native')
    for repeat in range(2):
        for k in range(4):v[k].add_(.0001*(repeat+1))
        v[4].logical_not_();graph.replay()
        close(out,evaluate(v,'torch'),dtype);close(t,jvp(v,ds,'torch')[1],dtype,True)
    with torch.cuda.stream(stream):
        leaves=list(inputs(4097,3,D,dtype));w=torch.ones_like(leaves[2])
        def reverse():return torch.autograd.grad(evaluate(leaves,'native'),leaves[:4],w)
        for _ in range(3):reverse()
    torch.cuda.current_stream().wait_stream(stream);rgraph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(rgraph,stream=stream):captured=reverse()
    for repeat in range(2):
        with torch.no_grad():
            for k in range(4):leaves[k].add_(.001*(repeat+1))
            leaves[4].logical_not_()
        rgraph.replay()
        for a,b in zip(captured,grads(evaluate(leaves,'torch'),leaves,w)):close(a,b,dtype,True)
    for k in range(5):
        leaf=list(inputs(7,2,D,dtype));o=evaluate(leaf,'native')
        with torch.no_grad():leaf[k].copy_(leaf[k])
        with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(o.sum(),leaf[0])
    _,t=jvp(leaves,directions(leaves),'native')
    with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(t.sum(),leaves[0])


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('threads',[32,64,256])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_block_sizes(threads,dtype,D):
    v=inputs(257,3,D,dtype);ds=directions(v);out=continuity(*v,threads=threads);close(out,evaluate(v,'torch'),dtype);w=torch.ones_like(out)
    for a,b in zip(grads(out,v,w),grads(evaluate(v,'torch'),v,w)):close(a,b,dtype,True)
    with torch.autograd.forward_ad.dual_level():
        dual=[z if d is None else torch.autograd.forward_ad.make_dual(z,d) for z,d in zip(v,ds)]
        _,t=torch.autograd.forward_ad.unpack_dual(continuity(*dual,threads=threads))
    close(t,jvp(v,ds,'torch')[1],dtype,True)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
def test_metadata():
    v=list(inputs(7,2,2,torch.float32))
    with pytest.raises(RuntimeError,match='dtype/device'):continuity(*[z.double() if k==0 else z for k,z in enumerate(v)])
    with pytest.raises(RuntimeError,match='block size'):continuity(*v,threads=17)
    with pytest.raises(RuntimeError,match='vector shape'):continuity(*[z[:,:,:1] if k==1 else z for k,z in enumerate(v)])
