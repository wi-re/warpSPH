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
    from torch.utils._python_dispatch import TorchDispatchMode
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
    class NoDouble(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            from torch.utils._pytree import tree_flatten
            leaves,_=tree_flatten((args,kwargs or {}))
            assert not any(isinstance(x,torch.Tensor) and x.dtype==torch.float64 for x in leaves),func
            result=func(*args,**(kwargs or {}))
            leaves,_=tree_flatten(result)
            assert not any(isinstance(x,torch.Tensor) and x.dtype==torch.float64 for x in leaves),func
            return result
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
