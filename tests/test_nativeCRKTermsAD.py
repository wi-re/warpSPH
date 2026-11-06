"""CRK coefficient closure: reference algebra, derivatives and native dispatch."""
import os
import pytest
import torch
from warpSPH.modules.crk.native.nt_terms import compute_terms
from warpSPHCore.crk import computeCRKTermsWarp

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def fixture(dim,dtype=torch.float64,n=3,*,nonsymmetric=False):
    gen=torch.Generator(device=DEVICE).manual_seed(714)
    def rand(*shape):return torch.randn(*shape,generator=gen,device=DEVICE,dtype=dtype)
    a=rand(n,dim,dim)
    m2=a@a.mT+2*torch.eye(dim,device=DEVICE,dtype=dtype)
    if nonsymmetric:m2=m2+.2*rand(n,dim,dim)
    fields=(4+rand(n).abs(),.2*rand(n,dim),m2,.2*rand(n,dim),.2*rand(n,dim,dim),.2*rand(n,dim,dim,dim))
    counts=torch.full((n,),12,device=DEVICE,dtype=torch.int32)
    return fields,counts


def reference(counts,*fields):
    return computeCRKTermsWarp(*fields,counts,torch.ones_like(fields[0]))


def scalar(outputs):return torch.stack([(v.sin()+.1*v.square()).sum() for v in outputs]).sum()


def close(actual,expected,dtype=torch.float64):
    eps=3e-10 if dtype==torch.float64 else 3e-4
    if isinstance(actual,tuple):
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=eps,atol=eps)
    else:torch.testing.assert_close(actual,expected,rtol=eps,atol=eps)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('nonsymmetric',[False,True])
def test_primal_all_input_vjp_and_jvp(dim,dtype,nonsymmetric):
    fields,counts=fixture(dim,dtype,nonsymmetric=nonsymmetric)
    fields=tuple(v.requires_grad_() for v in fields)
    native=lambda *f:compute_terms(*f,counts)
    ref=lambda *f:reference(counts,*f)
    out=native(*fields);expected=ref(*fields);close(out,expected,dtype)
    bars=tuple(torch.cos(v.detach()) for v in out)
    close(torch.autograd.grad(out,fields,bars),torch.autograd.grad(expected,fields,bars),dtype)
    ds=tuple(torch.sin(v.detach()) for v in fields)
    tangent=torch.func.jvp(native,fields,ds)[1]
    close(tangent,torch.func.jvp(ref,fields,ds)[1],dtype)
    # Independent adjoint identity checks every input, including all matrix entries.
    values,pullback=torch.func.vjp(native,*fields)
    lhs=sum((a*b).sum() for a,b in zip(tangent,bars))
    rhs=sum((a*b).sum() for a,b in zip(ds,pullback(bars)))
    close(lhs,rhs,dtype)


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_masks_schur_threshold_and_nonfinite_inactive_rows(dim,dtype):
    fields,counts=fixture(dim,dtype,n=8)
    fields=list(fields)
    counts[1]=1;fields[2][2]=0
    # Full-rank spatial moments with dependent augmented constraints.
    fields[2][3]=torch.eye(dim,device=DEVICE,dtype=dtype);fields[1][3]=0;fields[1][3,0]=2;fields[0][3]=4
    fields[0][4]=float('inf');fields[0][5]=float('nan')
    counts[6]=0
    for f in fields:f[6]=float('nan')
    fields[2][7]=torch.eye(dim,device=DEVICE,dtype=dtype);fields[1][7]=0;fields[1][7,0]=2
    fields[0][7]=4+64*torch.finfo(dtype).eps
    fields=tuple(f.requires_grad_() for f in fields)
    out=compute_terms(*fields,counts);expected=reference(counts,*fields);close(out,expected,dtype)
    assert torch.equal(out[0][1:],torch.ones_like(out[0][1:]))
    for o in out[1:]:assert torch.count_nonzero(o[1:])==0
    bars=tuple(torch.ones_like(v) for v in out)
    gradients=torch.autograd.grad(out,fields,bars)
    close(gradients,torch.autograd.grad(expected,fields,bars),dtype)
    for g in gradients:assert torch.isfinite(g).all() and torch.count_nonzero(g[1:])==0
    ds=tuple(torch.ones_like(v) for v in fields)
    tangent=torch.func.jvp(lambda *f:compute_terms(*f,counts),fields,ds)[1]
    for t in tangent:assert torch.isfinite(t).all() and torch.count_nonzero(t[1:])==0


@pytest.mark.parametrize('dim',[2,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_selected_rank_and_repeated_singular_values(dim,dtype):
    fields,counts=fixture(dim,dtype,n=2)
    fields=list(fields)
    large=1e8 if dtype==torch.float32 else 1e17
    fields[2]=torch.eye(dim,device=DEVICE,dtype=dtype).repeat(2,1,1)
    fields[2][0]=torch.eye(dim,device=DEVICE,dtype=dtype)*3  # repeated retained values
    fields[2][1,:-1,:-1]*=large  # retained / discarded directions, determinant nonzero
    fields=tuple(v.requires_grad_() for v in fields)
    native=lambda *f:compute_terms(*f,counts)
    ref=lambda *f:reference(counts,*f)
    out=native(*fields);expected=ref(*fields);close(out,expected,dtype)
    bars=tuple(torch.ones_like(v) for v in out)
    close(torch.autograd.grad(out,fields,bars),torch.autograd.grad(expected,fields,bars),dtype)
    ds=tuple(torch.ones_like(v) for v in fields)
    close(torch.func.jvp(native,fields,ds)[1],torch.func.jvp(ref,fields,ds)[1],dtype)


@pytest.mark.parametrize('dim',[1,2,3])
def test_gradcheck_gradgradcheck_and_third_derivative(dim):
    fields,counts=fixture(dim,n=1,nonsymmetric=True)
    fields=tuple(v.requires_grad_() for v in fields)
    fn=lambda *f:compute_terms(*f,counts)
    assert torch.autograd.gradcheck(fn,fields,fast_mode=True)
    assert torch.autograd.gradgradcheck(fn,fields,fast_mode=True)
    def derivatives(op):
        value=scalar(op(*fields));results=[]
        for order in range(3):
            gradients=torch.autograd.grad(value,fields,create_graph=True)
            results.extend(gradients)
            value=sum((g*torch.cos(f)).sum() for g,f in zip(gradients,fields))
        return tuple(results)
    close(derivatives(fn),derivatives(lambda *f:reference(counts,*f)))


@pytest.mark.parametrize('mode',['jacrev','jacfwd','hessian','functional','classic','legacy','vmap','empty_vmap'])
def test_transform_composition(mode):
    fields,counts=fixture(2,n=2)
    fields=tuple(v.requires_grad_() for v in fields)
    def native(x):return torch.stack([v.sum() for v in compute_terms(x,*fields[1:],counts)])
    def ref(x):return torch.stack([v.sum() for v in reference(counts,x,*fields[1:])])
    x=fields[0];dx=torch.cos(x.detach())
    if mode in ('jacrev','jacfwd','hessian'):
        transform=getattr(torch.func,mode)
        close(transform(native)(x),transform(ref)(x))
    elif mode=='functional':
        def run(fn):return torch.autograd.functional.jvp(fn,x,dx,create_graph=True)[1]
        actual,expected=run(native),run(ref);close(actual,expected)
        close(torch.autograd.grad(actual.sum(),fields),torch.autograd.grad(expected.sum(),fields))
    elif mode=='classic':
        with torch.autograd.forward_ad.dual_level():
            dual=torch.autograd.forward_ad.make_dual(x,dx)
            out=torch.autograd.forward_ad.unpack_dual(native(dual)).tangent
            expected=torch.autograd.forward_ad.unpack_dual(ref(dual)).tangent
        close(out,expected)
        close(torch.autograd.grad(out.sum(),fields),torch.autograd.grad(expected.sum(),fields))
    elif mode=='legacy':
        bars=torch.eye(4,device=x.device,dtype=x.dtype)
        a=torch.autograd.grad(native(x),fields,bars,is_grads_batched=True,create_graph=True)
        b=torch.autograd.grad(ref(x),fields,bars,is_grads_batched=True,create_graph=True)
        close(a,b)
        close(torch.autograd.grad(sum(v.sum() for v in a),fields),torch.autograd.grad(sum(v.sum() for v in b),fields))
    else:
        size=0 if mode=='empty_vmap' else 3
        xs=x.unsqueeze(0).expand(size,*x.shape).clone().requires_grad_()
        a=torch.vmap(native)(xs);b=torch.vmap(ref)(xs);close(a,b)
        close(torch.autograd.grad(a.sum(),(xs,*fields[1:])),torch.autograd.grad(b.sum(),(xs,*fields[1:])))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('n',[0,1,5])
def test_empty_noncontiguous_and_shared_input_accumulation(dim,n):
    fields,counts=fixture(dim,n=n*2)
    fields=tuple(v[::2].requires_grad_() for v in fields);counts=counts[::2]
    # m1 and dm0 share the same input; both product contributions must accumulate.
    fields=(fields[0],fields[1],fields[2],fields[1],fields[4],fields[5])
    out=compute_terms(*fields,counts);expected=reference(counts,*fields)
    close(out,expected)
    close(torch.autograd.grad(scalar(out),fields),torch.autograd.grad(scalar(expected),fields))


def test_public_route_uses_native_with_reference_primals_forbidden(monkeypatch):
    from warpSPH.modules.crk import terms
    fields,counts=fixture(2,n=2)
    fields=tuple(v.requires_grad_() for v in fields)
    def forbidden(*args,**kw):raise AssertionError('reference primal used by native coefficient AD')
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    monkeypatch.setattr(terms,'computeCRKTermsTorch',forbidden)
    monkeypatch.setattr(torch.linalg,'pinv',forbidden)
    monkeypatch.setattr(terms.wp,'launch',forbidden)
    fn=lambda *f:terms.computeCRKTerms(*f,counts,torch.ones_like(fields[0]))
    value=scalar(fn(*fields));gradients=torch.autograd.grad(value,fields,create_graph=True)
    torch.autograd.grad(sum(g.sum() for g in gradients),fields)
    torch.func.jvp(fn,fields,tuple(torch.ones_like(v) for v in fields))


@pytest.mark.skipif(DEVICE!='cuda',reason='CUDA stream/capture contract')
def test_current_stream_capture_replay_products_and_higher(capture_without_device_gc):
    fields,counts=fixture(3,torch.float64,n=4)
    fields=tuple(v.requires_grad_() for v in fields)
    ds=tuple(torch.ones_like(v) for v in fields)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    def run():
        out=compute_terms(*fields,counts)
        gradient=torch.autograd.grad(scalar(out),fields,create_graph=True)
        higher=torch.autograd.grad(sum(g.sum() for g in gradient),fields)
        tangent=torch.func.jvp(lambda *f:compute_terms(*f,counts),fields,ds)[1]
        return out,gradient,higher,tangent
    with torch.cuda.stream(stream):
        for _ in range(3):run()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):captured=run()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    eager=run()
    for a,b in zip(captured,eager):close(a,b)
    with torch.no_grad():fields[0].add_(.15)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    eager=run()
    for a,b in zip(captured,eager):close(a,b)


@pytest.mark.parametrize('backend',['native','warp'])
def test_public_inference_and_ad_share_schur_limiter(monkeypatch,backend):
    from warpSPH.modules.crk.terms import computeCRKTerms
    from warpSPHCore import scalar_t
    import warp as wp
    dtype=torch.float32 if scalar_t==wp.float32 else torch.float64
    fields,counts=fixture(2,dtype,n=3)
    fields=list(fields);fields[2][1]=torch.eye(2,device=DEVICE,dtype=dtype)
    fields[1][1]=0;fields[1][1,0]=2;fields[0][1]=4
    fields[0][2]=float('inf')
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
    inference=computeCRKTerms(*fields,counts,torch.ones_like(fields[0]))
    fields=tuple(v.requires_grad_() for v in fields)
    out=computeCRKTerms(*fields,counts,torch.ones_like(fields[0]))
    close(inference,out,dtype)
    assert torch.equal(inference[0][1:],torch.ones_like(inference[0][1:]))
    for o in inference[1:]:assert torch.count_nonzero(o[1:])==0


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_native_small_inverse_rotated_scaled_spectra(dim,dtype):
    from warpSPH.modules.crk.native.nt_terms_ad import Inverse
    gen=torch.Generator(device=DEVICE).manual_seed(120)
    matrices=torch.randn(18,dim,dim,generator=gen,device=DEVICE,dtype=dtype)
    left=torch.linalg.qr(matrices).Q
    right=torch.linalg.qr(torch.roll(matrices,1,0)).Q
    spectra=torch.ones(18,dim,device=DEVICE,dtype=dtype)
    if dim>1:
        spectra[::3,-1]=0
        spectra[1::3,-1]=4*dim*torch.finfo(dtype).eps
        spectra[2::3,-1]=.1
    scales=torch.tensor([1e-12,1.,1e12],device=DEVICE,dtype=dtype).repeat_interleave(6)
    matrix=(left@torch.diag_embed(spectra)@right.mT)*scales[:,None,None]
    actual=Inverse.apply(matrix);expected=torch.linalg.pinv(matrix)
    # Normalize units to avoid a loose absolute tolerance hiding tiny inverses.
    tol=3e-5 if dtype==torch.float32 else 3e-13
    # Near-cutoff retained directions amplify forward solve roundoff. Compare
    # each inverse relative to its reference norm, including retained rank.
    norm=expected.abs().amax((-1,-2),keepdim=True)
    torch.testing.assert_close(actual/norm,expected/norm,rtol=0,atol=.04)
    stable=torch.arange(18,device=DEVICE)%3!=1
    torch.testing.assert_close((actual*scales[:,None,None])[stable],(expected*scales[:,None,None])[stable],rtol=tol,atol=tol)


@pytest.mark.parametrize('size',[0,2])
def test_vmap_native_products_including_empty_batches(size):
    fields,counts=fixture(2,n=2)
    x=fields[0].unsqueeze(0).expand(size,-1).clone()
    fn=lambda x:scalar(compute_terms(x,*fields[1:],counts))
    ref=lambda x:scalar(reference(counts,x,*fields[1:]))
    close(torch.vmap(torch.func.grad(fn))(x),torch.vmap(torch.func.grad(ref))(x))
    dx=torch.ones_like(x)
    fwd=lambda x,d:torch.func.jvp(fn,(x,),(d,))[1]
    rfwd=lambda x,d:torch.func.jvp(ref,(x,),(d,))[1]
    close(torch.vmap(fwd)(x,dx),torch.vmap(rfwd)(x,dx))


@pytest.mark.parametrize('dim',[1,2,3])
def test_coefficient_to_force_derivative_chain(dim):
    from dataclasses import replace
    from warpSPHCore import CRKState,get_torch_precision
    from test_nativeCRKAD import problem,call,bars_for,tolerance
    ctx,extras=problem(dim)
    qfields,qcounts=fixture(dim,get_torch_precision(),len(ctx.query.positions))
    rfields,rcounts=fixture(dim,get_torch_precision(),len(ctx.reference.positions))
    values=tuple(v.requires_grad_() for v in (*qfields,*rfields))
    def evaluate(backend,*f):
        terms=compute_terms if backend=='native' else lambda *args:reference(args[-1],*args[:-1])
        q=CRKState(*terms(*f[:6],qcounts));r=CRKState(*terms(*f[6:],rcounts))
        c=replace(ctx,corrections=replace(ctx.corrections,crk=(q,r)))
        return call(c,extras,backend)
    out=evaluate('native',*values);expected=evaluate('warp',*values)
    bars=bars_for(out)
    for a,b in zip(out,expected):torch.testing.assert_close(a,b,**tolerance(a.dtype))
    gradients=torch.autograd.grad(out,values,bars)
    reference_gradients=torch.autograd.grad(expected,values,bars)
    for a,b in zip(gradients,reference_gradients):torch.testing.assert_close(a,b,**tolerance(a.dtype))
    directions=tuple(torch.cos(v.detach())*.01 for v in values)
    tangent=torch.func.jvp(lambda *v:evaluate('native',*v),values,directions)[1]
    lhs=torch.stack([(a*b).sum() for a,b in zip(tangent,bars)]).sum()
    rhs=torch.stack([(a*b).sum() for a,b in zip(gradients,directions)]).sum()
    torch.testing.assert_close(lhs,rhs,**tolerance(lhs.dtype))


def test_deterministic_products():
    fields,counts=fixture(3)
    fields=tuple(v.requires_grad_() for v in fields)
    directions=tuple(torch.cos(v.detach()) for v in fields)
    def run():
        out=compute_terms(*fields,counts)
        return torch.autograd.grad(scalar(out),fields),torch.func.jvp(lambda *f:compute_terms(*f,counts),fields,directions)[1]
    before=run();enabled=torch.are_deterministic_algorithms_enabled()
    warn_only=torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        during=run()
    finally:torch.use_deterministic_algorithms(enabled,warn_only=warn_only)
    for a,b in zip(before,during):
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
