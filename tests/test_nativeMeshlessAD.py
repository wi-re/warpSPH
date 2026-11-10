"""Actual frontend material/time meshless path and package-owned temporal map."""
import os
from types import SimpleNamespace
import pytest
import torch
from torch.autograd import forward_ad
import warpSPHCore as sph
from warpSPHCore.mfm import MeshlessWarp, conserved
from warpSPH.modules.meshless.primitives import refreshPrimitives,primitives
from warpSPH.modules.meshless.operators import computeRates
from warpSPH.modules.meshless.stages import prepareStage,MeshlessStages
from warpSPH.configurations.meshless import MFMConfig,MFVConfig
from warpSPH.modules.meshless.context import wrap

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
DTYPE=sph.get_torch_precision()


def fixture(mode='MFM',temporal=None,steps=1,material=False):
    x=torch.tensor([[.11],[.42],[.83]],device=DEVICE,dtype=DTYPE)
    h=x.new_full((3,),.65)
    lo=x.new_zeros(1);hi=x.new_ones(1)
    domain=sph.DomainDescription(lo,hi,torch.ones(1,device=DEVICE,dtype=torch.bool),1)
    initial=MeshlessWarp.build(x,h,domain,sph.KernelFunctions.Wendland2,closure='none',backend='native')
    rho=x[:,0]*.1+1;vel=.2*x;pressure=1+.2*torch.sin(4*x[:,0])
    Q=conserved(rho*initial.volume,rho,vel,pressure,1.4)
    gamma=x.new_full((3,),1.4);gamma[1]=1.5 if material else 1.4
    dt=x.new_tensor([.001])
    values=tuple(v.detach().requires_grad_() for v in (x,h,lo,hi,Q,gamma,dt))
    cfg=SimpleNamespace(dim=1,kernel=sph.KernelFunctions.Wendland2)
    scheme=(MFMConfig if mode=='MFM' else MFVConfig)();scheme.nngb=3
    ids=torch.tensor([0,1,0],device=DEVICE,dtype=torch.int32) if material else None
    def run(v):
        pos,supports,lo,hi,Q,gamma,dt=v
        domain=sph.DomainDescription(lo,hi,torch.ones(1,device=DEVICE,dtype=torch.bool),1)
        for _ in range(steps):
            state=SimpleNamespace(positions=pos,supports=supports,Q=Q,lam=None)
            system=SimpleNamespace(state=state,domain=domain,adjacency=None,drivenParticles=None,inflowReservoir=None,meshlessStages=MeshlessStages())
            prepareStage(system,dt,cfg,scheme,0)
            ctx=system.meshlessContext
            # Supply differentiable material coefficients through the same rate
            # API used by the stage (material IDs are frozen control metadata).
            def rate(geom,quantity,prediction):
                rho,vel,pres=primitives(quantity,geom.volume,gamma)
                return computeRates(geom,rho,vel,pres,gamma,dt=prediction,mode=mode,materials=ids)
            if temporal is None:
                return rate(ctx.geom,Q,dt)
            from warpSPHIntegrators.drivers.mechanics.conserved_lagrangian import advance
            from warpSPH.modules.meshless.geometry import buildGeometry
            result=advance(temporal,Q,pos,ctx.vel,dt,ctx.geom,rates=rate,
                buildStage=lambda positions,previous:buildGeometry(positions,state.supports,None,cfg,scheme,domain),
                velocity=lambda quantity:quantity[:,1:-1]/quantity[:,0:1],wrap=lambda positions:wrap(positions,domain))
            pos=wrap(pos+dt*result.dxdt,domain);Q=Q+dt*result.dQdt;supports=state.supports
        return pos,Q,supports
    return values,run


def gradients(output,values,seed):
    out=(output,) if isinstance(output,torch.Tensor) else output
    seed=(seed,) if isinstance(seed,torch.Tensor) else seed
    return tuple(torch.zeros_like(x) if g is None else g for x,g in zip(values,torch.autograd.grad(out,values,seed,allow_unused=True)))


@pytest.mark.parametrize('mode',['MFM','MFV'])
@pytest.mark.parametrize('material',[False,True])
def test_actual_frontend_rates_geometry_gamma_device_time_products(monkeypatch,mode,material):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    values,run=fixture(mode,material=material)
    output=run(values);seed=torch.linspace(-.2,.8,output.numel(),device=DEVICE,dtype=DTYPE).reshape_as(output)
    g=gradients(output,values,seed)
    assert all(torch.isfinite(x).all() for x in g)
    directions=tuple(x.detach().cos()*.001 for x in values)
    with forward_ad.dual_level():tangent=forward_ad.unpack_dual(run(tuple(forward_ad.make_dual(x,t) for x,t in zip(values,directions)))).tangent
    tol=4e-5 if DTYPE==torch.float32 else 5e-10
    torch.testing.assert_close((tangent*seed).sum(),sum((a*b).sum() for a,b in zip(g,directions)),rtol=tol,atol=tol)
    if DTYPE==torch.float64:assert torch.autograd.gradcheck(lambda *v:run(v),values,fast_mode=True,check_forward_ad=True,atol=4e-5,rtol=1e-3)


@pytest.mark.parametrize('mode',['MFM','MFV'])
@pytest.mark.parametrize('temporal',['hancock','ssprk','kdk'])
def test_actual_stage_and_temporal_short_trajectory_products(monkeypatch,mode,temporal):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    values,run=fixture(mode,temporal,steps=2)
    output=run(values);seed=tuple(torch.linspace(-.2,.8,x.numel(),device=DEVICE,dtype=DTYPE).reshape_as(x) for x in output)
    g=gradients(output,values,seed);directions=tuple(x.detach().cos()*.001 for x in values)
    with forward_ad.dual_level():tangents=tuple(forward_ad.unpack_dual(x).tangent for x in run(tuple(forward_ad.make_dual(x,t) for x,t in zip(values,directions))))
    tol=4e-5 if DTYPE==torch.float32 else 5e-10
    torch.testing.assert_close(sum((t*s).sum() for t,s in zip(tangents,seed)),sum((a*b).sum() for a,b in zip(g,directions)),rtol=tol,atol=tol)
    if DTYPE==torch.float64:assert torch.autograd.gradcheck(lambda *v:run(v),values,fast_mode=True,check_forward_ad=True,atol=4e-5,rtol=1e-3)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph execution')
def test_native_scalar_gamma_primitives_changed_input_graph(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    Q=torch.tensor([[1.,.1,.2,3.],[2.,.3,.4,5.]],device=DEVICE,dtype=DTYPE)
    volume=Q.new_full((2,),.9)
    state=SimpleNamespace(Q=Q);geom=SimpleNamespace(volume=volume)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):refreshPrimitives(state,geom,1.4,32.,2)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):refreshPrimitives(state,geom,1.4,32.,2)
        Q[:,-1].add_(.25);volume.mul_(1.01);graph.replay()
    stream.synchronize()
    expected=primitives(Q,volume,1.4)
    for a,b in zip((state.densities,state.velocities,state.pressures),expected):torch.testing.assert_close(a,b)
    torch.testing.assert_close(state.soundspeeds,(1.4*expected[2]/expected[0]).sqrt())
