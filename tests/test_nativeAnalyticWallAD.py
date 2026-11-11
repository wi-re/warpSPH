"""Tiny real delta-SPH wall trajectories, products and complete restart.

These repeated two/four-step numerical fixtures intentionally omit video.
They exercise production stage timing, contact, shifting and history ownership.
"""
import os
import time
from pathlib import Path
import pytest
import torch
from warpSPH.runner import CaseSpec, run
from warpSPH.runner.runner import prepareContext
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPH.native import backend
from warpSPHCore._backend import BACKEND

pytestmark = pytest.mark.skipif(BACKEND!='native' or backend()!='native',reason='native runtime required')
DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
DTYPE=getattr(torch,os.environ.get('warpSPHCore_PRECISION','float32'))

from torch.utils._python_dispatch import TorchDispatchMode


class NoDouble(TorchDispatchMode):
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        from torch.utils._pytree import tree_flatten
        leaves,_=tree_flatten((args,kwargs or {}))
        assert not any(isinstance(x,torch.Tensor) and x.dtype==torch.float64 for x in leaves),func
        result=func(*args,**(kwargs or {}))
        leaves,_=tree_flatten(result)
        assert not any(isinstance(x,torch.Tensor) and x.dtype==torch.float64 for x in leaves),func
        return result


def trajectory(controls,steps=2):
    spec=CaseSpec(caseName=dambreakCase.name,scheme='deltaSPH',params=dict(dambreakCase.params)).merged(**dambreakCase.defaults).merged(
        device=DEVICE,nx=8,nSteps=steps,maxDt=1e-4,adaptiveDt=False,neighborBackend='native',cudaGraph=False,
        plot=False,video=False,store=False,progress=True,quiet=True,params=dict(dambreakCase.params,wallRepresentation='analytic'))
    # Sampling SDF normals need their own gradient even in an outer primal-only
    # numerical control. The live optimization inputs enter after construction.
    with torch.enable_grad():
        ctx=prepareContext(dambreakCase,spec)
        system=dambreakCase.buildSystem(ctx)
        dambreakCase.initialConditions(ctx,system)
    body=ctx.schemeConfig.boundaryProvider.rigidBodies[0]
    body.centerOfMass=body.centerOfMass+controls[:2]
    body.orientation=body.orientation+controls[2]
    # Exercise a continuous wall-shape control through the same production
    # provider, preserving the original rectangle/winding at the nominal input.
    from warpSPHBoundaries.scene.scene import BoxRep,SurfaceRep
    rep=body.representation.reps[0]
    surface=rep.surface() if isinstance(rep,BoxRep) else rep
    vertex_pattern=torch.sin(torch.arange(len(surface.vertices),device=DEVICE,dtype=surface.vertices.dtype)+.47)
    vertices=surface.vertices+controls[5]*vertex_pattern[:,None]*surface.vertices.new_tensor([.2,.3])
    body.representation.reps=[SurfaceRep(vertices,surface.edges,background=surface.background,conditioned=False)]
    state=system.state
    pattern=torch.sin(torch.arange(len(state.positions),dtype=DTYPE,device=DEVICE)+.31)
    state.positions=state.positions+controls[3]*pattern[:,None]*state.positions.new_tensor([.3,.2])
    state.supports=state.supports*(1+controls[4]*pattern)
    if DEVICE.startswith('cuda'):torch.cuda.synchronize()
    started=previous=time.perf_counter()
    for step in range(steps):
        result=ctx.integrator.function(state=system,f=ctx.stepFunction,dt=1e-4,config=ctx.config,schemeConfig=ctx.schemeConfig)
        assert result.step_status.successful
        system=result.state
        if DEVICE.startswith('cuda'):torch.cuda.synchronize()
        now=time.perf_counter()
        print('analytic AD step',step+1,'t',system.t,'step_ms',1000*(now-previous),'wall_s',now-started,flush=True)
        previous=now
    state=system.state
    return torch.cat([state.positions.reshape(-1),state.velocities.reshape(-1),state.densities.reshape(-1)])


def test_actual_short_trajectory_products(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    control=torch.tensor([0.,0.,.013,0.,0.,0.],device=DEVICE,dtype=DTYPE,requires_grad=True)
    direction=control.new_tensor([.03,-.02,.01,.02,.01,.01])
    output=trajectory(control)
    load=torch.cos(torch.arange(output.numel(),device=DEVICE,dtype=DTYPE)*.31)
    reverse=torch.autograd.grad(output,control,load)[0]
    with torch.autograd.forward_ad.dual_level():
        result=trajectory(torch.autograd.forward_ad.make_dual(control,direction))
        primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
    torch.testing.assert_close(primal,output,rtol=0,atol=0)
    single=DTYPE==torch.float32
    torch.testing.assert_close((reverse.double()*direction.double()).sum(),(load.double()*tangent.double()).sum(),rtol=4e-5 if single else 3e-9,atol=4e-6 if single else 3e-10)
    # Independent FP32 step-size screening resolves this fixture at 1e-2;
    # 1e-3 rounds three position components beyond the unchanged error bound.
    eps=1e-2 if single else 1e-4
    # Separate controls plus a combined direction prevent cancellation masking a
    # missing query, support, translation or rotation derivative.
    for d in (*direction.diag(),direction):
        with torch.autograd.forward_ad.dual_level():
            result=trajectory(torch.autograd.forward_ad.make_dual(control,d))
            product=torch.autograd.forward_ad.unpack_dual(result).tangent
        with torch.no_grad():
            difference=(trajectory(control+eps*d)-trajectory(control-eps*d))/(2*eps)
        torch.testing.assert_close(product,difference,rtol=4e-3 if single else 3e-7,atol=4e-5 if single else 3e-9)


def test_analytic_complete_restart(tmp_path,monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    def execute(steps,resume=None):
        return run(dambreakCase,scheme='deltaSPH',device=DEVICE,nx=8,nSteps=steps,maxDt=1e-4,dt=1e-4,
            neighborBackend='native',execution='eager',plot=False,video=False,show=False,quiet=True,progress=True,
            cudaGraph=False,pipelineOutputs=False,store=True,storeMode='states',storeInterval=1,
            exportRoot=str(tmp_path/('resumed' if resume else str(steps))),
            params=dict(wallRepresentation='analytic',targetDt=1e-4),
            **(dict(resumeFrom=str(resume),resumeStepOffset=2) if resume else {}))
    full=execute(4)
    first=execute(2)
    resumed=execute(2,Path(first.exportPath)/'trajectory/finalState.h5')
    for label,result in (('full',full),('first',first),('resumed',resumed)):
        print('analytic restart',label,'wall_s',result.wallTime,'step_ms',result.series('stepTime_ms').tolist(),flush=True)
    assert not full.diverged and not resumed.diverged and full.state.t==resumed.state.t
    def identical(a,b):
        if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
        elif hasattr(a,'__dataclass_fields__'):
            for name in a.__dataclass_fields__:identical(getattr(a,name),getattr(b,name))
        else:assert a==b
    for name,value in vars(full.state.state).items():
        if isinstance(value,torch.Tensor):identical(value,getattr(resumed.state.state,name))
    from warpSPH.evaluation.nativeLayout import HISTORY_ROWS
    for name in (*HISTORY_ROWS,'dtPrev','deltaStages'):
        if hasattr(full.state,name):identical(getattr(full.state,name),getattr(resumed.state,name))
    a=full.ctx.schemeConfig.boundaryProvider
    b=resumed.ctx.schemeConfig.boundaryProvider
    assert a.box_mode==b.box_mode=='polygon'
    for left,right in zip(a.rigidBodies,b.rigidBodies):
        for name in ('centerOfMass','orientation','linearVelocity','angularVelocity','load'):
            identical(getattr(left,name,None),getattr(right,name,None))


def test_stage_detector_reuses_live_wall(monkeypatch):
    import importlib
    delta=importlib.import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    make_wall,detect=delta.evaluateStageWall,delta.detectFreeSurface
    walls=[];detectors=[]
    def stage(*args,**kwargs):
        wall=make_wall(*args,**kwargs)
        assert wall.kin is wall.agg.adj._kinematics
        walls.append(wall)
        return wall
    def detector(*args,**kwargs):
        assert kwargs['wall'] is walls[-1]
        detectors.append(kwargs['wall'])
        return detect(*args,**kwargs)
    monkeypatch.setattr(delta,'evaluateStageWall',stage)
    monkeypatch.setattr(delta,'detectFreeSurface',detector)
    # Live inputs force fresh tapes across RHS calls; reuse is only within
    # one stage, never across RK evaluations or changed positions/body pose.
    output=trajectory(torch.tensor([0.,0.,.013,0.,0.,0.],device=DEVICE,dtype=DTYPE,requires_grad=True))
    assert len(walls)==len(detectors)==4 and len({id(w) for w in walls})==4
    assert output.isfinite().all()


def test_fp32_wall_continuity_contract():
    from types import SimpleNamespace
    from warpSPH.modules.analyticBoundary.wallTerms import wallContinuity
    # Inputs are independent, rounded FP32 values, including a zero-gradient
    # row and a tiny gradient whose squared FP32 norm underflows.
    rho=torch.tensor([.97,1.03,.99,1.01],device=DEVICE,dtype=torch.float32)
    v=torch.tensor([[.13,-.27],[.3,.11],[-.4,.2],[.07,.19]],device=DEVICE,dtype=torch.float32)
    g=torch.tensor([[[.4,-.2],[0.,0.],[1e-30,-2e-30],[-.1,.3]],
                    [[-.3,.5],[.2,.1],[0.,0.],[.6,-.4]]],device=DEVICE,dtype=torch.float32)
    body=torch.sin(torch.arange(16,device=DEVICE,dtype=torch.float32)).reshape(2,4,2)*.07
    values=(rho,v,g,body)
    controls=tuple(x.detach().clone().requires_grad_() for x in values)
    directions=tuple(torch.cos(torch.arange(x.numel(),device=DEVICE,dtype=x.dtype)+.3).reshape_as(x)*.03 for x in values)
    def evaluate(args):
        density,velocity,gradient,wall_velocity=args
        wall=SimpleNamespace(dtype=torch.float32,G=gradient,kin=SimpleNamespace(velocity=wall_velocity),pinned=[False,False])
        return wallContinuity(wall,density,velocity)
    with NoDouble():output=evaluate(controls)
    # The independent reference retains the original normal/magnitude formula.
    def reference(args):
        density,velocity,gradient,wall_velocity=args
        out=torch.zeros_like(density)
        for bi in range(len(gradient)):
            magnitude=gradient[bi].norm(dim=1)
            normal=gradient[bi]/magnitude.clamp(min=1e-300)[:,None]
            out=out+2*density*((velocity-wall_velocity[bi])*normal).sum(1)*magnitude
        return out
    torch.testing.assert_close(output.double(),reference(tuple(x.double() for x in values)),rtol=4e-6,atol=4e-8)
    load=output.new_tensor([.2,-.3,.4,.7])
    with NoDouble():reverse=torch.autograd.grad(output,controls,load)
    for selected in [0,1,2,3,None]:
        d=tuple(x if selected is None or i==selected else torch.zeros_like(x) for i,x in enumerate(directions))
        with torch.autograd.forward_ad.dual_level(),NoDouble():
            result=evaluate(tuple(torch.autograd.forward_ad.make_dual(x,y) for x,y in zip(controls,d)))
            primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
        torch.testing.assert_close(primal,output,rtol=0,atol=0)
        lhs=sum((x.double()*y.double()).sum() for x,y in zip(reverse,d))
        rhs=(load.double()*tangent.double()).sum()
        torch.testing.assert_close(lhs,rhs,rtol=4e-5,atol=4e-6)
        eps=1e-5
        plus=tuple(x.double()+eps*y.double() for x,y in zip(values,d))
        minus=tuple(x.double()-eps*y.double() for x,y in zip(values,d))
        difference=(reference(plus)-reference(minus))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)


@pytest.mark.parametrize('clamp',[False,True])
@pytest.mark.parametrize('per_body',[False,True])
def test_fp32_wall_pressure_contract(clamp,per_body):
    from types import SimpleNamespace
    from warpSPH.modules.analyticBoundary.wallTerms import wallPressureAcceleration
    # Positive/negative pressures, active/partial/inactive clamps, zero G and
    # rows on both sides of the existing gradient-denominator threshold.
    pressure=torch.tensor([.3,-.2,.1,.7,-.4,.6],device=DEVICE,dtype=torch.float32)
    sign=torch.tensor([1.,-1.,1.,-1.,1.,-1.],device=DEVICE,dtype=torch.float32)
    rho=torch.tensor([.97,1.03,.99,1.01,1.02,.98],device=DEVICE,dtype=torch.float32)
    G=torch.tensor([[[.4,-.2],[.3,.2],[-.2,.1],[0.,0.],[2e-6,-1e-6],[2e-5,1e-5]],
                    [[-.3,.5],[.2,-.1],[.1,.4],[0.,0.],[1e-6,2e-6],[-2e-5,1e-5]]],device=DEVICE,dtype=torch.float32)
    offset=torch.tensor([[-.15,-.5,.2,0.,-.8,-.4],[.1,-.3,-.4,0.,.2,-.1]],device=DEVICE,dtype=torch.float32)
    A=offset[:,:,None]*G
    mass=pressure.new_tensor(1.)
    support=pressure.new_tensor(1.)
    values=(pressure,sign,rho,G,A,mass,support)
    row_scale=pressure.new_tensor([1.,1.,1.,1.,1e5,1e5])[:,None]
    controls=tuple(x.detach().clone().requires_grad_() for x in values)
    # Scale geometry directions with each row so FD stays on the selected
    # threshold/clamp branches, including the tiny-gradient rows.
    directions=[]
    for i,x in enumerate(values):
        scale=x.abs().clamp_min(1e-7) if i in (3,4) else torch.ones_like(x)
        directions.append(torch.cos(torch.arange(x.numel(),device=DEVICE,dtype=x.dtype)+.37).reshape_as(x)*scale*.02)
    def evaluate(args):
        P,s,density,gradient,hydro,M,H=args
        wall=SimpleNamespace(dtype=torch.float32,G=gradient,A=hydro)
        return wallPressureAcceleration(wall,P,s,density,wallMass=M,h=H,clamp=clamp,perBody=per_body)*row_scale
    def reference(args):
        P,s,density,gradient,hydro,M,H=args
        pp=P.clamp_min(0)
        if clamp:
            q=(hydro*gradient).sum(2)/(gradient*gradient).sum(2).clamp_min((1e-5*M/H)**2)
            theta=torch.where(q<0,(pp[None]/(-q).clamp_min(1e-300)).clamp(0,1),torch.ones_like(q))
            hydro=hydro-((1-theta)*q)[:,:,None]*gradient
        acc=-((pp+s*P)[None,:,None]*gradient+hydro)/density[None,:,None]
        return (acc if per_body else acc.sum(0))*row_scale.double()
    with NoDouble():output=evaluate(controls)
    torch.testing.assert_close(output.double(),reference(tuple(x.double() for x in values)),rtol=4e-6,atol=4e-8)
    load=torch.cos(torch.arange(output.numel(),device=DEVICE,dtype=output.dtype)*.31).reshape_as(output)
    active_controls=controls if clamp else controls[:5]
    with NoDouble():reverse=torch.autograd.grad(output,active_controls,load)
    for selected in [*range(7 if clamp else 5),None]:
        d=tuple(x if selected is None or i==selected else torch.zeros_like(x) for i,x in enumerate(directions))
        with torch.autograd.forward_ad.dual_level(),NoDouble():
            result=evaluate(tuple(torch.autograd.forward_ad.make_dual(x,y) for x,y in zip(controls,d)))
            primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
        torch.testing.assert_close(primal,output,rtol=0,atol=0)
        lhs=sum((x.double()*y.double()).sum() for x,y in zip(reverse,d))
        rhs=(load.double()*tangent.double()).sum()
        torch.testing.assert_close(lhs,rhs,rtol=4e-5,atol=4e-6)
        eps=1e-5
        plus=tuple(x.double()+eps*y.double() for x,y in zip(values,d))
        minus=tuple(x.double()-eps*y.double() for x,y in zip(values,d))
        difference=(reference(plus)-reference(minus))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)


def test_fp32_wall_pressure_guard_and_ties():
    from types import SimpleNamespace
    from warpSPH.modules.analyticBoundary.wallTerms import wallPressureAcceleration
    # Exact selected-branch ties: q=pp=0 is inactive, q=-pp < 0 retains the
    # existing theta=1 upper-clamp derivative, and |G|^2=eps^2 is tested below.
    P=torch.tensor([.5,0.],device=DEVICE,dtype=torch.float32,requires_grad=True)
    G=P.new_tensor([[[1.,0.],[1.,0.]]])
    A=P.new_tensor([[[-.5,0.],[0.,0.]]]).requires_grad_()
    wall=SimpleNamespace(dtype=torch.float32,G=G,A=A)
    with NoDouble():
        output=wallPressureAcceleration(wall,P,torch.ones_like(P),torch.ones_like(P))
        dA=torch.autograd.grad(output.sum(),A)[0]
    torch.testing.assert_close(dA,P.new_tensor([[[0.,-1.],[-1.,-1.]]]),rtol=0,atol=0)
    gradient=P.new_tensor([[[1.,0.]]]).requires_grad_()
    hydro=P.new_tensor([[[-.5,0.]]])
    tied=SimpleNamespace(dtype=torch.float32,G=gradient,A=hydro)
    with NoDouble():
        value=wallPressureAcceleration(tied,P.new_tensor([.1]),P.new_tensor([1.]),P.new_tensor([1.]),h=1e-5)
        derivative=torch.autograd.grad(value.sum(),gradient)[0]
    torch.testing.assert_close(derivative,P.new_tensor([[[-.1,-.6]]]),rtol=4e-6,atol=4e-8)
    # Do not replace an unrepresentable FP32 guard with zero or a weaker floor.
    with pytest.raises(ValueError,match='squared clamp threshold'):
        wallPressureAcceleration(wall,P,torch.ones_like(P),torch.ones_like(P),h=1e30)


def test_fp32_wall_pressure_changed_input_graph():
    if not DEVICE.startswith('cuda'):
        pytest.skip('CUDA graph replay requires CUDA')
    from types import SimpleNamespace
    from warpSPH.modules.analyticBoundary.wallTerms import wallPressureAcceleration
    P=torch.tensor([.2,-.1,.4],device=DEVICE,dtype=torch.float32)
    sign=torch.tensor([1.,-1.,1.],device=DEVICE,dtype=torch.float32)
    rho=torch.tensor([.98,1.02,1.01],device=DEVICE,dtype=torch.float32)
    G=P.new_tensor([[[.4,-.2],[2e-6,-1e-6],[.1,.3]]])
    A=-.7*G
    mass,support=P.new_tensor(1.),P.new_tensor(1.)
    scale=P.new_tensor([1.,1e5,1.])[:,None]
    wall=SimpleNamespace(dtype=torch.float32,G=G,A=A)
    def evaluate():return wallPressureAcceleration(wall,P,sign,rho,wallMass=mass,h=support)*scale
    with torch.no_grad():
        for _ in range(3):evaluate()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):captured=evaluate()
        graph.replay();before=captured.clone()
        # Cross clamp branches and change the live threshold/geometry/fields.
        P.copy_(P.new_tensor([1.,-.3,-.2]));rho.add_(.01)
        G.mul_(1.1);A.mul_(.9);mass.fill_(1.2);support.fill_(.7)
        graph.replay();after=captured.clone()
        torch.testing.assert_close(after,evaluate(),rtol=0,atol=0)
        assert not torch.equal(before,after)
        pp=P.double().clamp_min(0);gradient=G.double();hydro=A.double()
        q=(hydro*gradient).sum(2)/(gradient*gradient).sum(2).clamp_min((1e-5*mass.double()/support.double())**2)
        theta=torch.where(q<0,(pp[None]/(-q).clamp_min(1e-300)).clamp(0,1),torch.ones_like(q))
        hydro=hydro-((1-theta)*q)[:,:,None]*gradient
        expected=(-((pp+sign.double()*P.double())[None,:,None]*gradient+hydro)/rho.double()[None,:,None]).sum(0)*scale.double()
        torch.testing.assert_close(after.double(),expected,rtol=4e-6,atol=4e-8)
