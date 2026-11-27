"""First-order fused pressure/load contracts; tiny algebraic fixtures omit video."""
import os
import pytest
import torch
from warpSPH.modules.analyticBoundary.pressureLoads import pressureLoads

DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


def inputs(n, b, d, dtype, case='ordinary'):
    i=torch.arange(n,device=DEVICE,dtype=dtype);axis=torch.arange(d,device=DEVICE,dtype=dtype)
    body=torch.arange(b,device=DEVICE,dtype=dtype)
    G=((1+.2*body[:,None,None])*(.12+.03*torch.sin(.11*i[:,None]+.7*axis))[None]).contiguous()
    if case=='clamp':G=G*1e-5
    if case=='zero':G=torch.zeros_like(G)
    A=-.3*G+.01*G.flip(-1)
    P=.12+.2*torch.sin(.13*i);surface=(i.to(torch.int32)%4==0).to(torch.int32)
    rho=1+.02*torch.cos(.09*i)
    V=(.03*torch.sin(.21*i[None,:,None]+.3*axis+.2*body[:,None,None])).contiguous()
    x=.3*torch.sin(.17*i[:,None]+.4*axis)
    m=(.8+.1*torch.sin(.07*i))/max(n,1);c=.1*torch.sin(.7*body[:,None]+.4*axis)
    return tuple(v.requires_grad_() if k!=3 else v for k,v in enumerate((G,A,P,surface,rho,V,x,m,c,G.new_tensor([(1e-5/.25)**2]))))


def directions(values):
    return tuple(None if k==3 else (.03*torch.cos(torch.arange(v.numel(),device=v.device,dtype=v.dtype)*.31).reshape(v.shape)*(v.abs()+(.01 if k not in (0,1,7,9) else 0))) for k,v in enumerate(values))


def evaluate(values, backend, tiled=True):
    return pressureLoads(*values,backend=backend,tiled=tiled)


def jvp(values, dirs, backend, tiled=True):
    with torch.autograd.forward_ad.dual_level():
        dual=[v if d is None else torch.autograd.forward_ad.make_dual(v,d) for v,d in zip(values,dirs)]
        p,t=torch.autograd.forward_ad.unpack_dual(evaluate(dual,backend,tiled))
    return p,t


def close(a,b,dtype,gradient=False):
    atol,rtol=((4e-6,4e-5) if gradient else (6e-8,2e-6)) if dtype==torch.float32 else (2e-16,3e-14)
    torch.testing.assert_close(a.double(),b.double(),atol=atol,rtol=rtol)


@pytest.mark.parametrize('backend',['torch','native'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('tiled',[False,True])
@pytest.mark.parametrize('n,b,case',[(0,2,'ordinary'),(7,1,'ordinary'),(257,3,'ordinary'),(960,2,'ordinary'),(129,2,'clamp'),(33,2,'zero'),(17,0,'ordinary')])
def test_products(backend,dtype,d,tiled,n,b,case):
    if backend=='native' and not DEVICE.startswith('cuda'):pytest.skip('CUDA native operator')
    v=inputs(n,b,d,dtype,case);ds=directions(v)
    out=evaluate(v,backend,tiled);ref=evaluate(v,'torch');close(out,ref,dtype)
    p,t=jvp(v,ds,backend,tiled);_,rt=jvp(v,ds,'torch');close(p,out,dtype);close(t,rt,dtype)
    w=torch.cos(torch.arange(out.numel(),device=DEVICE,dtype=dtype)).reshape(out.shape)
    leaves=tuple(z for k,z in enumerate(v) if k!=3)
    grads=torch.autograd.grad(out,leaves,w,retain_graph=True)
    refgrads=torch.autograd.grad(ref,leaves,w)
    for g,r in zip(grads,refgrads):close(g,r,dtype,True)
    lhs=sum((g.double()*ds[k].double()).sum() for g,k in zip(grads,[0,1,2,4,5,6,7,8,9]))
    rhs=(w.double()*t.double()).sum();close(lhs,rhs,dtype,True)
    # Central differences of separately evaluated Torch equations, at identical
    # rounded inputs. FP32 is screened against a matched all-FP64 control.
    wide=tuple(z.detach() if k==3 else z.detach().double() for k,z in enumerate(v))
    eps=1e-5
    plus=tuple(z if ds[k] is None else z+eps*ds[k].double() for k,z in enumerate(wide))
    minus=tuple(z if ds[k] is None else z-eps*ds[k].double() for k,z in enumerate(wide))
    fd=(evaluate(plus,'torch')-evaluate(minus,'torch'))/(2*eps)
    torch.testing.assert_close(t.double(),fd,atol=(6e-8 if dtype==torch.float32 else 2e-16)+2e-11,rtol=2e-6 if dtype==torch.float32 else 3e-14)
    # Saved live inputs are per call. New storage must not replace a prior tape.
    changed=tuple(z if k==3 else (z+.001*(k+1) if k in (2,6,8) else z.clone()) for k,z in enumerate(v))
    fresh=evaluate(changed,backend,tiled);close(fresh,evaluate(changed,'torch'),dtype)
    again=torch.autograd.grad(out,leaves,w)
    for g,old in zip(again,grads):torch.testing.assert_close(g,old,rtol=0,atol=0)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('d',[2,3])
def test_individual_slots_strides_and_clamp_ties(dtype,d):
    v=list(inputs(7,2,d,dtype))
    # Include P=0, q=0, q+pp=0, and gg=threshold. The derivative convention
    # at these nondifferentiable ties is parity with Torch, not a central FD.
    with torch.no_grad():
        v[2][0]=0;v[1][:,1]=0;v[2][2]=.25
        v[0][:,2]=0;v[0][:,2,0]=1;v[1][:,2]=-.25*v[0][:,2]
        v[0][:,3]=0;v[0][:,3,0]=1;v[9].fill_(1)
        v[1][:,3]=-.25*v[0][:,3];v[2][3]=.125;v[4][3]=1
    strided=[]
    for z in v:
        if z.ndim==1 and z.numel()==1:strided.append(z);continue
        storage=z.new_empty((2*z.shape[0],*z.shape[1:]));view=storage[::2]
        with torch.no_grad():view.copy_(z)
        strided.append(view.requires_grad_(z.is_floating_point()))
    v=tuple(strided);base=directions(v);leaves=[z for k,z in enumerate(v) if k!=3]
    w=evaluate(v,'torch').new_tensor(1.).expand(2,2,3 if d==2 else 6) # zero-stride cotangent
    for k in [0,1,2,4,5,6,7,8,9]:
        ds=tuple(base[j] if j==k else None for j in range(10))
        _,t=jvp(v,ds,'native');_,ref=jvp(v,ds,'torch');close(t,ref,dtype,True)
        # Request only one gradient (mask); tangents can be absent independently.
        g=torch.autograd.grad(evaluate(v,'native'),v[k],w)[0]
        r=torch.autograd.grad(evaluate(v,'torch'),v[k],w)[0];close(g,r,dtype,True)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA capture requires CUDA')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_capture_replay_stream_and_saved_input_version(dtype,capture_without_device_gc):
    v=tuple(z.detach() for z in inputs(960,2,3,dtype));ds=directions(v)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate(v,'native');jvp(v,ds,'native')
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=evaluate(v,'native');_,t=jvp(v,ds,'native')
    for repeat in range(2):
        for k in (2,6,8):v[k].add_(.001*(repeat+1))
        graph.replay();close(out,evaluate(v,'torch'),dtype);close(t,jvp(v,ds,'torch')[1],dtype)
    leaf=list(inputs(7,2,2,dtype));out=evaluate(leaf,'native')
    with torch.no_grad():leaf[8].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):
        torch.autograd.grad(out.sum(),leaf[8])


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_missing_directions_masks_reverse_capture_and_higher_order(dtype,capture_without_device_gc):
    v=list(inputs(257,2,3,dtype));ds=directions(v)
    # Each call requests exactly one leaf; other controls still carry their live
    # values and can independently acquire a forward tangent.
    for k in [0,1,2,4,5,6,7,8,9]:
        isolated=tuple(z.detach().requires_grad_(j==k) for j,z in enumerate(v))
        out=evaluate(isolated,'native');g=torch.autograd.grad(out.sum(),isolated[k])[0]
        ref=evaluate(isolated,'torch');r=torch.autograd.grad(ref.sum(),isolated[k])[0]
        close(g,r,dtype,True)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    w=torch.ones((2,2,6),device=DEVICE,dtype=dtype)
    def reverse():
        return torch.autograd.grad(evaluate(v,'native'),[z for j,z in enumerate(v) if j!=3],w)
    with torch.cuda.stream(stream):
        v=[z.detach().clone().requires_grad_(k!=3) for k,z in enumerate(v)]
        for _ in range(3):reverse()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=reverse()
    for repeat in range(2):
        with torch.no_grad():
            for k in (2,6,8):v[k].add_(.001*(repeat+1))
        graph.replay()
        ref=torch.autograd.grad(evaluate(v,'torch'),[z for j,z in enumerate(v) if j!=3],w)
        for a,b in zip(captured,ref):close(a,b,dtype,True)
    _,t=jvp(v,ds,'native')
    with pytest.raises(NotImplementedError,match='first-order'):
        torch.autograd.grad(t.sum(),v[6])


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_live_support_and_wall_mass_threshold(dtype):
    from warpSPH.modules.analyticBoundary.wallTerms import wallPressureThreshold
    v=tuple(z.detach() for z in inputs(129,2,3,dtype,'clamp'))
    h=v[2].new_tensor(.25,requires_grad=True);wm=v[2].new_tensor(1.,requires_grad=True)
    dh=h.new_tensor(.013);dw=wm.new_tensor(-.021)
    def apply(H,W,backend):
        t=wallPressureThreshold(W,H,dtype,H.device)
        return evaluate((*v[:9],t),backend)
    native=apply(h,wm,'native');reference=apply(h,wm,'torch')
    g=torch.autograd.grad(native.sum(),(h,wm));r=torch.autograd.grad(reference.sum(),(h,wm))
    for a,b in zip(g,r):
        close(a,b,dtype,True);assert a.abs()>0
    with torch.autograd.forward_ad.dual_level():
        H=torch.autograd.forward_ad.make_dual(h,dh);W=torch.autograd.forward_ad.make_dual(wm,dw)
        _,t=torch.autograd.forward_ad.unpack_dual(apply(H,W,'native'))
        _,rt=torch.autograd.forward_ad.unpack_dual(apply(H,W,'torch'))
    close(t,rt,dtype)
    close(g[0]*dh+g[1]*dw,t.sum(),dtype,True)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA native operator')
def test_native_metadata_guards():
    v=inputs(17,2,3,torch.float32)
    for k,bad in [(0,v[0][...,:2]),(3,v[3].long()),(4,v[4].double()),
                  (6,v[6].cpu()),(8,v[8][:,:2]),(9,v[9].expand(2))]:
        changed=list(v);changed[k]=bad
        with pytest.raises(RuntimeError):evaluate(changed,'native')
    for options in [dict(threads=31),dict(particles_per_tile=0),dict(particles_per_tile=2**31)]:
        with pytest.raises(RuntimeError):pressureLoads(*v,**options)
    with pytest.raises(ValueError,match='backend'):pressureLoads(*v,backend='warp')
