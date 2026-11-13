"""Selected-wall contact first-order contracts; tiny algebraic fixtures omit video."""
import os
import pytest
import torch
from warpSPH.modules.analyticBoundary.contactImpulse import contactImpulse, _selectedVelocityTorch

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def inputs(N,B,D,dtype,case='sparse'):
    i=torch.arange(N,device=DEVICE,dtype=dtype);a=torch.arange(D,device=DEVICE,dtype=dtype);b=torch.arange(B,device=DEVICE,dtype=dtype)
    x=.3*torch.sin(.13*i[:,None]+.7*a)
    C=.08*torch.cos(.3*b[:,None]+.4*a);V=.03*torch.sin(.2*b[:,None]+.5*a)
    omega=(.17+.03*b) if D==2 else .1*torch.cos(.4*b[:,None]+.6*a)
    n=torch.cos(.17*i[:,None]+.4*a);n=n/n.norm(dim=1,keepdim=True)
    h=x.new_tensor(.1);d=.1*h*torch.ones_like(i)
    index=torch.arange(N,device=DEVICE,dtype=torch.long)%max(B,1)
    if not B:index.fill_(-1)
    covered=torch.ones(N,device=DEVICE,dtype=torch.bool) if B else torch.zeros(N,device=DEVICE,dtype=torch.bool)
    near=torch.ones_like(covered) if case=='dense' else (torch.arange(N,device=DEVICE)%8==0)
    pinned=(torch.arange(B,device=DEVICE)%3==1)
    uw=_selectedVelocityTorch(x,d,n,C,V,omega,index,pinned);v=uw-.2*n
    if case=='separating':v=uw+.2*n
    if case=='outside':d=.3*h*torch.ones_like(d)
    if case=='clamp':d=-.4*h*torch.ones_like(d)
    if case=='missing':index.fill_(-1);covered.zero_()
    if case=='galilean':v=uw
    return tuple(z.detach().requires_grad_(k<8) for k,z in enumerate((x,v,d,n,C,V,omega,h,near,covered,index,pinned)))


def directions(values):
    return tuple(.03*torch.cos(torch.arange(z.numel(),device=z.device,dtype=z.dtype)*.31).reshape(z.shape)*(z.abs()+.01) if k<8 else None for k,z in enumerate(values))


def evaluate(v,backend):return contactImpulse(*v,backend=backend)


def jvp(v,ds,backend):
    with torch.autograd.forward_ad.dual_level():
        dual=[z if d is None else torch.autograd.forward_ad.make_dual(z,d) for z,d in zip(v,ds)]
        p,t=torch.autograd.forward_ad.unpack_dual(evaluate(dual,backend))
    return p,torch.zeros_like(p) if t is None else t


def close(a,b,dtype,gradient=False):
    atol,rtol=((4e-6,4e-5) if gradient else (6e-8,2e-6)) if dtype==torch.float32 else (2e-16,3e-14)
    torch.testing.assert_close(a.double(),b.double(),atol=atol,rtol=rtol)


def grads(out,v,w):
    if not out.requires_grad:return tuple(torch.zeros_like(z) for z in v[:8])
    g=torch.autograd.grad(out,v[:8],w,allow_unused=True,retain_graph=True)
    return tuple(torch.zeros_like(z) if a is None else a for a,z in zip(g,v[:8]))


@pytest.mark.parametrize('backend',['torch','native'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
@pytest.mark.parametrize('N,B,case',[(0,2,'sparse'),(17,0,'missing'),(7,1,'dense'),(960,2,'sparse'),(4097,3,'dense'),(129,3,'separating'),(33,2,'outside'),(129,2,'clamp'),(17,2,'galilean'),(17,2,'missing')])
def test_products(backend,dtype,D,N,B,case):
    if backend=='native' and not DEVICE.startswith('cuda'):pytest.skip('CUDA native operator')
    v=inputs(N,B,D,dtype,case);ds=directions(v)
    out=evaluate(v,backend);ref=evaluate(v,'torch');close(out,ref,dtype)
    p,t=jvp(v,ds,backend);_,rt=jvp(v,ds,'torch');close(p,out,dtype);close(t,rt,dtype,True)
    w=torch.cos(torch.arange(out.numel(),device=DEVICE,dtype=dtype)).reshape(out.shape)
    g=grads(out,v,w);rg=grads(ref,v,w)
    for a,b in zip(g,rg):close(a,b,dtype,True)
    lhs=sum((a.double()*d.double()).sum() for a,d in zip(g,ds[:8]));rhs=(w.double()*t.double()).sum();close(lhs,rhs,dtype,True)
    # Independent central differences of Torch equations, with identical rounded
    # inputs promoted together. Skip switch ties; test their convention below.
    if case!='galilean':
        wide=tuple(z.detach().double() if k<8 else z for k,z in enumerate(v));eps=1e-5
        plus=tuple(z+eps*ds[k].double() if k<8 else z for k,z in enumerate(wide))
        minus=tuple(z-eps*ds[k].double() if k<8 else z for k,z in enumerate(wide))
        fd=(evaluate(plus,'torch')-evaluate(minus,'torch'))/(2*eps)
        torch.testing.assert_close(t.double(),fd,atol=6e-8 if dtype==torch.float32 else 2e-11,rtol=2e-6 if dtype==torch.float32 else 2e-8)
    saved=out.detach().clone();changed=list(v)
    for k in (0,4,6):changed[k]=v[k]+.001*(k+1)
    close(evaluate(changed,backend),evaluate(changed,'torch'),dtype)
    torch.testing.assert_close(out,saved,rtol=0,atol=0)
    for a,b in zip(grads(out,v,w),g):torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_slots_strides_and_switches(dtype,D):
    v=list(inputs(17,2,D,dtype,'dense'))
    with torch.no_grad():
        v[2][0]=-.25*v[7] # clamp inclusive derivative convention
        v[2][1]=.25*v[7] # strict close switch, inactive
        v[1][2]=_selectedVelocityTorch(v[0],v[2],v[3],v[4],v[5],v[6],v[10],v[11])[2] # strict vn switch
    strided=[]
    for z in v:
        if z.ndim==0:strided.append(z.detach().clone().requires_grad_());continue
        storage=z.new_empty((2*z.shape[0],*z.shape[1:]));view=storage[::2]
        with torch.no_grad():view.copy_(z)
        strided.append(view.detach().requires_grad_(z.is_floating_point()))
    # Actual box distance/normal channel views have a shared wider row stride.
    storage=v[0].new_empty((len(v[0]),D+1));storage[:,0]=v[2];storage[:,1:]=v[3]
    strided[2]=storage[:,0].detach().requires_grad_();strided[3]=storage[:,1:].detach().requires_grad_()
    v=tuple(strided);ds=directions(v);w=v[0].new_tensor(1.).expand(v[0].shape)
    for k in range(8):
        directions_k=tuple(ds[j] if j==k else None for j in range(12))
        close(jvp(v,directions_k,'native')[1],jvp(v,directions_k,'torch')[1],dtype,True)
        isolated=tuple(z.detach().requires_grad_(j==k) for j,z in enumerate(v))
        close(torch.autograd.grad(evaluate(isolated,'native'),isolated[k],w)[0],torch.autograd.grad(evaluate(isolated,'torch'),isolated[k],w)[0],dtype,True)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_capture_replay_versions_and_first_order(dtype,D,capture_without_device_gc):
    v=tuple(z.detach() for z in inputs(960,2,D,dtype,'dense'));ds=directions(v)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate(v,'native');jvp(v,ds,'native')
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=evaluate(v,'native');_,t=jvp(v,ds,'native')
    for repeat in range(2):
        for k in (0,2,4,5,6,7):v[k].add_(.0001*(repeat+1))
        v[8][::3].logical_not_();v[9][::5].logical_not_();v[10].copy_(1-v[10]);v[11].logical_not_()
        graph.replay();close(out,evaluate(v,'torch'),dtype);close(t,jvp(v,ds,'torch')[1],dtype,True)
    w=torch.ones_like(v[0])
    with torch.cuda.stream(stream):
        leaves=list(inputs(4097,2,D,dtype,'dense'))
        def reverse():return torch.autograd.grad(evaluate(leaves,'native'),leaves[:8],wlarge)
        wlarge=torch.ones_like(leaves[0])
        for _ in range(3):reverse()
    torch.cuda.current_stream().wait_stream(stream);rgraph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(rgraph,stream=stream):captured=reverse()
    with torch.no_grad():
        for k in (0,4,6,7):leaves[k].add_(.001)
        leaves[8][::3].logical_not_();leaves[10].copy_(1-leaves[10]);leaves[11].logical_not_()
    rgraph.replay()
    for a,b in zip(captured,grads(evaluate(leaves,'torch'),leaves,wlarge)):close(a,b,dtype,True)
    for k in (0,7,8,9,10,11):
        leaf=list(inputs(7,2,D,dtype,'dense'));o=evaluate(leaf,'native')
        with torch.no_grad():leaf[k].copy_(leaf[k])
        with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(o.sum(),leaf[0])
    _,t=jvp(leaves,directions(leaves),'native')
    with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(t.sum(),leaves[0])


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
def test_metadata():
    v=list(inputs(7,2,2,torch.float32,'dense'))
    with pytest.raises(RuntimeError,match='dtype/device'):contactImpulse(*[z.double() if k==4 else z for k,z in enumerate(v)])
    with pytest.raises(RuntimeError,match='block size'):contactImpulse(*v,threads=17)
    with pytest.raises(RuntimeError,match='vector shape'):contactImpulse(*[z[:,:1] if k==3 else z for k,z in enumerate(v)])


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('threads',[32,64,256])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('D',[2,3])
def test_block_sizes(threads,dtype,D):
    v=inputs(4097,2,D,dtype,'dense');ds=directions(v)
    out=contactImpulse(*v,threads=threads);close(out,evaluate(v,'torch'),dtype)
    w=torch.ones_like(out)
    for a,b in zip(grads(out,v,w),grads(evaluate(v,'torch'),v,w)):close(a,b,dtype,True)
    with torch.autograd.forward_ad.dual_level():
        dual=[z if d is None else torch.autograd.forward_ad.make_dual(z,d) for z,d in zip(v,ds)]
        _,t=torch.autograd.forward_ad.unpack_dual(contactImpulse(*dual,threads=threads))
    close(t,jvp(v,ds,'torch')[1],dtype,True)
