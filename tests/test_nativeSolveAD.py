"""Real native pressure residual solve against independent dense equations."""
from dataclasses import replace
from types import SimpleNamespace
import math,os
import pytest,torch
from torch.autograd import forward_ad
import warpSPHCore as sph
from warpSPHCore.linalg import AdjointOptions
from warpSPH.modules.iisph.adjoint import solveIISPHImplicit

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu');DTYPE=sph.get_torch_precision()


def fixture(linearSolver="gmres"):
    x=torch.tensor([[.12,.18],[.38,.24],[.71,.17],[.27,.66],[.79,.72]],device=DEVICE,dtype=DTYPE)
    n=len(x);t=torch.arange(n,device=DEVICE,dtype=DTYPE)
    values=(x,.88+.015*t,torch.zeros(2,device=DEVICE,dtype=DTYPE),torch.ones(2,device=DEVICE,dtype=DTYPE),.19+.013*t,1+.001*t.cos(),.03*(3*x).sin(),x.new_tensor(.1),x.new_tensor(1.),.002*(4*x).cos(),.001*(3*x).sin(),torch.cat((x.new_tensor([.003]),x.new_zeros(n-1))))
    values=tuple(v.detach().requires_grad_() for v in values)
    adj=sph.AdjacencyList(None,torch.arange(n,device=DEVICE,dtype=sph.get_torch_index_dtype()).repeat(n),torch.full((n,),n,device=DEVICE,dtype=torch.int32),torch.arange(n,device=DEVICE,dtype=sph.get_torch_offset_dtype())*n,n,n,numEdges=n*n)
    free=torch.arange(1,n,device=DEVICE)
    def solve(v,reference=False):
        x,h,lo,hi,mass,rho,vel,dt,rho0,W,aW,prescribed=v
        domain=sph.DomainDescription(lo,hi,torch.ones(2,device=DEVICE,dtype=torch.bool),2)
        state=sph.ParticleState(x,h,mass,torch.zeros(n,device=DEVICE,dtype=torch.int32),rho)
        if reference:return independent(v,free)
        tol=3e-5 if DTYPE==torch.float32 else 1e-10
        result=solveIISPHImplicit(state,SimpleNamespace(kernel=sph.KernelFunctions.Wendland2,domain=domain),adj,vel,dt,rho0,freeIndices=free,prescribedPressure=prescribed,wallGradient=W,boundaryAcceleration=aW,options=AdjointOptions(rootAtol=tol,rootRtol=0,linearAtol=tol*.1,linearRtol=tol*.1,maxiter=24,restart=8),linearSolver=linearSolver)
        return result.normalizedPressure,result.acceleration,result.report
    return values,solve,adj


def independent(v,free):
    x,h,lo,hi,mass,rho,vel,dt,rho0,W,aW,prescribed=v;n=len(x)
    dx=x[:,None]-x[None];L=hi-lo;dx=dx-torch.floor(dx/L+.5)*L
    r=dx.norm(dim=-1);zq=r/h[:,None];zr=r/h[None,:]
    gq=-140/math.pi*(1-zq).clamp_min(0)**3/h[:,None]**4
    gr=-140/math.pi*(1-zr).clamp_min(0)**3/h[None,:]**4
    g=gq[...,None]*dx
    V=mass/rho0;ratio=rho/rho0;G=(V[None,:,None]*g).sum(1)+W
    def C(field):return (V[None,:]*((field[:,None]-field[None])*g).sum(-1)).sum(1)+(field*W).sum(1)
    # No contact interpolation: public contactPressure is zero in fluid-only cases.
    def F(q):return -G*(q/ratio**2)[:,None]-(V[None,:,None]*(q/ratio**2)[None,:,None]*g).sum(1)
    source=(1-ratio)/dt**2-C(vel)/dt-C(aW)
    A=torch.stack([C(F(e)) for e in torch.eye(n,device=x.device,dtype=x.dtype)],1)
    zero=prescribed.index_fill(0,free,0)
    y=torch.linalg.solve(A[free][:,free],(source-A@zero)[free])
    q=torch.index_copy(zero,0,free,y)
    return q,F(q),None


def gradient(out,v,seed):
    grads=torch.autograd.grad(out,v,seed,allow_unused=True)
    return tuple(torch.zeros_like(p) if g is None else g for p,g in zip(v,grads))


@pytest.mark.parametrize('linearSolver',['gmres','dense'])
def test_native_pressure_root_vjp_jvp_and_independent_direction(monkeypatch,linearSolver):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');v,solve,_=fixture(linearSolver)
    a,b=solve(v),solve(v,True);tol=2e-4 if DTYPE==torch.float32 else 2e-9
    for x,y in zip(a[:2],b[:2]):torch.testing.assert_close(x,y,atol=tol,rtol=tol)
    seed=tuple(torch.linspace(-.3,.7,x.numel(),device=DEVICE,dtype=DTYPE).reshape_as(x) for x in a[:2])
    ga,gb=gradient(a[:2],v,seed),gradient(b[:2],v,seed)
    for k,(x,y) in enumerate(zip(ga,gb)):torch.testing.assert_close(x,y,atol=tol,rtol=tol,msg=lambda m:f'parameter {k}: {m}')
    directions=tuple(.001*p.detach().cos() for p in v)
    # The prescribed vector has zero free entries by definition.
    directions=(*directions[:-1],directions[-1]*torch.tensor([1,0,0,0,0],device=DEVICE,dtype=DTYPE))
    with forward_ad.dual_level():
        out=solve(tuple(forward_ad.make_dual(p,d) for p,d in zip(v,directions)))
        tangent=tuple(forward_ad.unpack_dual(p).tangent for p in out[:2])
    torch.testing.assert_close(sum((t*s).sum() for t,s in zip(tangent,seed)),sum((g*d).sum() for g,d in zip(gb,directions)),atol=tol,rtol=tol)
    assert a[2].rootResidual<=a[2].rootThreshold and a[2].adjoint[-1]['residual']<=a[2].adjoint[-1]['threshold']
    if DTYPE==torch.float64:
        eps=1e-4
        plus=solve(tuple(p.detach()+eps*d for p,d in zip(v,directions)),True)
        minus=solve(tuple(p.detach()-eps*d for p,d in zip(v,directions)),True)
        for t,p,m in zip(tangent,plus[:2],minus[:2]):torch.testing.assert_close(t,(p-m)/(2*eps),atol=2e-8,rtol=2e-6)


@pytest.mark.parametrize('linearSolver',['gmres','dense'])
def test_composed_pressure_steps_geometry_history_and_short_trajectory(monkeypatch,linearSolver):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');v,solve,_=fixture(linearSolver);tol=5e-4 if DTYPE==torch.float32 else 2e-8
    def trajectory(values,reference):
        fields=list(values)
        for _ in range(3):
            q,a,_=solve(tuple(fields),reference)
            fields[6]=fields[6]+fields[7]*a
            fields[0]=fields[0]+fields[7]*fields[6]
            fields[5]=fields[5]+fields[7]*.0001*fields[6].sum(-1)
        return fields[0],fields[6],fields[5]
    a,b=trajectory(v,False),trajectory(v,True)
    seed=tuple(p.detach().sin()+.1 for p in a)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=tol,rtol=tol)
    ga,gb=gradient(a,v,seed),gradient(b,v,seed)
    for k,(x,y) in enumerate(zip(ga,gb)):torch.testing.assert_close(x,y,atol=tol,rtol=tol,msg=lambda m:f'parameter {k}: {m}')
    directions=tuple(.001*p.detach().cos() for p in v)
    directions=(*directions[:-1],directions[-1]*torch.tensor([1,0,0,0,0],device=DEVICE,dtype=DTYPE))
    with forward_ad.dual_level():
        dual=trajectory(tuple(forward_ad.make_dual(p,d) for p,d in zip(v,directions)),False)
        tangent=tuple(forward_ad.unpack_dual(p).tangent for p in dual)
    torch.testing.assert_close(sum((t*s).sum() for t,s in zip(tangent,seed)),sum((g*d).sum() for g,d in zip(gb,directions)),atol=tol,rtol=tol)


@pytest.mark.parametrize('linearSolver',['gmres','dense'])
def test_solve_topology_replacement_is_explicit(monkeypatch,linearSolver):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');v,solve,adj=fixture(linearSolver);result=solve(v)
    adj.paddedJ=adj.paddedJ.clone()
    with pytest.raises(RuntimeError,match='controls changed'):
        result[0].sum().backward()


def test_dense_pressure_factor_rejects_singular_system(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    values,solve,_=fixture('dense')
    values=list(values)
    # Coincident particles and zero wall gradient give a zero pressure action,
    # while the density defect still gives a nonzero physical RHS.
    values[0]=torch.zeros_like(values[0]).requires_grad_()
    values[9]=torch.zeros_like(values[9]).requires_grad_()
    with pytest.raises(RuntimeError,match='singular'):
        solve(tuple(values))
