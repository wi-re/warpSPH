"""Ordinary load arithmetic, independent force/moment products and live inputs.

Tiny algebraic/capture fixtures intentionally omit video. No exact cancellation
recovery requirement: FP64 is an accuracy control, not a bitwise target.
"""
import os
from types import SimpleNamespace
import pytest
import torch
from warpSPH.modules.analyticBoundary.wallTerms import wallLoads

DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


def inputs(n, dtype):
    i = torch.arange(n, device=DEVICE, dtype=dtype)
    x = torch.stack((.4 * torch.sin(.17*i), .3 * torch.cos(.13*i)), -1)
    m = (.8 + .1 * torch.sin(.07*i)) / n
    c = x.new_tensor([[-.12, .08], [.17, -.06]])
    a = torch.stack((torch.sin(.11*i), .7 + torch.cos(.19*i)), -1)
    p = torch.stack((a, .6*a + .03))
    v = torch.stack((.03*a + .01, -.02*a + .01))
    return tuple(t.requires_grad_() for t in (p, v, x, m, c))


def products(values, directions):
    """Independent scalar force/moment equations in the wider control dtype."""
    p, v, x, m, c = (t.double() for t in values)
    dp, dv, dx, dm, dc = (t.double() for t in directions)
    rows=[]; tangents=[]
    for a, da in ((p, dp), (v, dv)):
        terms=[]; dterms=[]
        for b in range(len(c)):
            fx=-m*a[b, :, 0]; fy=-m*a[b, :, 1]
            dfx=-dm*a[b, :, 0]-m*da[b, :, 0]
            dfy=-dm*a[b, :, 1]-m*da[b, :, 1]
            rx=x[:, 0]-c[b, 0]; ry=x[:, 1]-c[b, 1]
            drx=dx[:, 0]-dc[b, 0]; dry=dx[:, 1]-dc[b, 1]
            terms.append(torch.stack((fx.sum(), fy.sum(), (rx*fy-ry*fx).sum())))
            dterms.append(torch.stack((dfx.sum(), dfy.sum(), (drx*fy+rx*dfy-dry*fx-ry*dfx).sum())))
        rows.append(torch.stack(terms));tangents.append(torch.stack(dterms))
    return torch.stack(rows), torch.stack(tangents)


@pytest.mark.parametrize('n', [7, 257])
@pytest.mark.parametrize('precision', ['float32', 'float64', 'mixed'])
def test_load_primal_products_and_moment_shift(n, precision):
    dtype = torch.float64 if precision == 'float64' else torch.float32
    values=list(inputs(n,dtype))
    if precision == 'mixed': values[-1]=values[-1].detach().double().requires_grad_()
    directions=tuple(.03*torch.cos(torch.arange(t.numel(),device=DEVICE,dtype=t.dtype)*.31).reshape(t.shape) for t in values)
    result=wallLoads(*values)
    assert result.dtype == (torch.float32 if precision=='float32' else torch.float64)
    reference, derivative=products(values, directions)
    atol,rtol=(6e-8,2e-6) if precision=='float32' else (2e-16,3e-14)
    torch.testing.assert_close(result.double(),reference,atol=atol,rtol=rtol)
    weight=torch.cos(torch.arange(result.numel(),device=DEVICE,dtype=result.dtype)).reshape(result.shape)
    reverse=torch.autograd.grad(result,values,weight)
    with torch.autograd.forward_ad.dual_level():
        dual=wallLoads(*(torch.autograd.forward_ad.make_dual(t,d) for t,d in zip(values,directions)))
        primal,tangent=torch.autograd.forward_ad.unpack_dual(dual)
    torch.testing.assert_close(primal,result,rtol=0,atol=0)
    torch.testing.assert_close(tangent.double(),derivative,atol=atol,rtol=rtol)
    lhs=sum((g.double()*d.double()).sum() for g,d in zip(reverse,directions))
    rhs=(weight.double()*tangent.double()).sum()
    # VJPs return each input's storage dtype, including FP32 leaves in mixed mode.
    # Use the existing impact-product transpose budget for FP32 gradients;
    grad_atol,grad_rtol=(4e-6,4e-5) if dtype==torch.float32 else (atol,rtol)
    torch.testing.assert_close(lhs,rhs,atol=grad_atol,rtol=grad_rtol)
    # Independently differenced scalar equations, at the same rounded inputs.
    wide=tuple(t.detach().double() for t in values);dirs=tuple(d.double() for d in directions);eps=1e-5
    plus=products(tuple(t+eps*d for t,d in zip(wide,dirs)),dirs)[0]
    minus=products(tuple(t-eps*d for t,d in zip(wide,dirs)),dirs)[0]
    torch.testing.assert_close(tangent.double(),(plus-minus)/(2*eps),atol=atol+2e-11,rtol=rtol)
    # Translation of the complete configuration leaves the torque invariant.
    p,v,x,m,c=values;shift=x.new_tensor([.08,-.04])
    translated=wallLoads(p,v,x+shift,m,c+shift.to(c))
    torch.testing.assert_close(translated,result,atol=grad_atol,rtol=grad_rtol)
    # Moving the moment origin changes torque by -shift cross force.
    shifted=wallLoads(p,v,x,m,c+shift.to(c))
    expected=result.clone();expected[...,2]-=shift[0]*result[...,1]-shift[1]*result[...,0]
    torch.testing.assert_close(shifted,expected,atol=grad_atol,rtol=grad_rtol)


@pytest.mark.parametrize('qualified',[True,False])
@pytest.mark.parametrize('shared',[False,True])
def test_booking_precision_and_live_centers(monkeypatch,qualified,shared):
    from warpSPH.modules.analyticBoundary import stages
    p,v,x,m,c=inputs(17,torch.float32)
    bodies=[SimpleNamespace(centerOfMass=center,dynamic=True,load=None) for center in c.unbind()]
    provider=SimpleNamespace(rigidBodies=bodies,compute_dtype=lambda _:torch.float32 if qualified else torch.float64)
    state=SimpleNamespace(positions=x,masses=m,pressures=m,densities=m,surfaceIndicators=m)
    cfg=SimpleNamespace(analyticWallLoads=True,wallViscosityClosure='mirror')
    wall=SimpleNamespace(support=.1,wm=1.)
    monkeypatch.setattr(stages,'antuonoSwitch',lambda *args:None)
    monkeypatch.setattr(stages,'wallPressureAcceleration',lambda *args,**kwargs:p)
    from warpSPH.modules.analyticBoundary import viscosity
    def viscosity_call(*args,**kwargs):
        assert not shared, 'Same-RHS contributions must not be recomputed'
        return v
    monkeypatch.setattr(viscosity,'computeWallViscosity',viscosity_call)
    kwargs={'wallViscosityParts':v} if shared else {}
    stages.bookWallLoads(wall,None,state,None,cfg,None,provider,**kwargs)
    result=torch.stack([b.load for b in bodies],1)
    assert result.dtype==(torch.float32 if qualified else torch.float64)
    grads=torch.autograd.grad(result[...,2].sum(),(x,m,c,p,v))
    assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)
    # A second booking keeps the destination tensor used by graph replay live.
    previous=[b.load for b in bodies]
    stages.bookWallLoads(wall,None,state,None,cfg,None,provider,**kwargs)
    assert all(a is b.load for a,b in zip(previous,bodies))


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA capture requires CUDA')
def test_load_changed_input_capture():
    values=tuple(t.detach() for t in inputs(257,torch.float32))
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):wallLoads(*values)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):result=wallLoads(*values)
    for k in range(2):
        for i,t in enumerate(values):t.add_(.0001*(i+1))
        graph.replay()
        torch.testing.assert_close(result,wallLoads(*values),rtol=0,atol=0)
