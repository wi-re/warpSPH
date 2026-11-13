"""Tiny real delta-SPH wall trajectories, products and complete restart.

These repeated two/four-step numerical fixtures intentionally omit video.
They exercise production stage timing, contact, shifting and history ownership.
"""
import os
import sys
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
import pytest
import torch
if __name__=='__main__':
    from warpSPHBootstrap import bootstrap
    bootstrap(precision=os.environ['warpSPHCore_PRECISION'])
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


def trajectory(controls,steps=2,boxes=False,pressure='hydrostatic',base=None,shapeControls=True,twoBoxes=False,surfaceGeometry=False):
    spec=CaseSpec(caseName=dambreakCase.name,scheme='deltaSPH',params=dict(dambreakCase.params)).merged(**dambreakCase.defaults).merged(
        device=DEVICE,nx=8,nSteps=steps,maxDt=1e-4,adaptiveDt=False,neighborBackend='native',cudaGraph=False,
        plot=False,video=False,store=False,progress=True,quiet=True,params=dict(dambreakCase.params,wallRepresentation='analytic'))
    if twoBoxes:
        spec=spec.merged(params=dict(spec.params,obstacleActive=True,obstacleType='squareMiddle',maxExtent=.375,offsetX=-1.25,aoa=11.))
    # Sampling SDF normals need their own gradient even in an outer primal-only
    # numerical control. The live optimization inputs enter after construction.
    with torch.enable_grad():
        ctx=prepareContext(dambreakCase,spec)
        system=dambreakCase.buildSystem(ctx)
        dambreakCase.initialConditions(ctx,system)
    ctx.schemeConfig.analyticWallPressure=pressure
    body=ctx.schemeConfig.boundaryProvider.rigidBodies[0]
    if twoBoxes:
        # Derivative controls need a differentiable pressure branch. At exactly
        # rho=rho0, P=0 has the existing selected max(P,0) derivative, whereas
        # central differences cross both sides. Capture the small positive bias
        # in the common rounded inputs before the FP64 reference is constructed.
        system.state.densities=system.state.densities*(1+system.state.densities.new_tensor(1e-5))
    if base is not None:
        assert boxes
        cfg=ctx.schemeConfig
        state=system.state
        if not base:
            base.update(state={name:getattr(state,name).detach().cpu().clone() for name in
                ('positions','velocities','supports','masses','densities')},
                body={name:getattr(body,name).detach().cpu().clone() for name in
                ('centerOfMass','orientation','linearVelocity','angularVelocity')},
                geometry={name:getattr(body.representation.reps[0],name).detach().cpu().clone() for name in ('lo','hi')},
                support=cfg._analyticSupport,sound=cfg.fluid.fixedSoundSpeed,
                gravity=float(torch.tensor(cfg.gravityConfig.magnitude,dtype=controls.dtype)))
            pattern=torch.sin(torch.arange(len(state.positions),dtype=controls.dtype,device=DEVICE)+.31)
            base['position_direction']=(pattern[:,None]*state.positions.new_tensor([.3,.2])).cpu()
            base['support_pattern']=pattern.cpu()
            if twoBoxes:
                second=cfg.boundaryProvider.rigidBodies[1]
                base['second_body']={name:getattr(second,name).detach().cpu().clone() for name in ('centerOfMass','orientation','linearVelocity','angularVelocity')}
                base['second_geometry']={name:getattr(second.representation.reps[0],name).detach().cpu().clone() for name in ('lo','hi')}
        for name,value in base['state'].items():setattr(state,name,value.to(controls).clone())
        for name,value in base['body'].items():setattr(body,name,value.to(controls).clone())
        for name,value in base['geometry'].items():setattr(body.representation.reps[0],name,value.to(controls).clone())
        cfg._analyticSupport=base['support'];cfg.fluid.fixedSoundSpeed=base['sound']
        cfg.gravityConfig.magnitude=base['gravity']
        if twoBoxes:
            second=cfg.boundaryProvider.rigidBodies[1]
            for name,value in base['second_body'].items():setattr(second,name,value.to(controls).clone())
            for name,value in base['second_geometry'].items():setattr(second.representation.reps[0],name,value.to(controls).clone())
    if twoBoxes:
        second=ctx.schemeConfig.boundaryProvider.rigidBodies[1]
        second.centerOfMass=second.centerOfMass+controls[6:8]
        second.orientation=second.orientation+controls[8]
    body.centerOfMass=body.centerOfMass+controls[:2]
    body.orientation=body.orientation+controls[2]
    # Exercise a continuous wall-shape control through the same production
    # provider, preserving the original rectangle/winding at the nominal input.
    from warpSPHBoundaries.scene.scene import BoxRep,SurfaceRep
    rep=body.representation.reps[0]
    if boxes:
        assert isinstance(rep,BoxRep)
        if shapeControls:
            rep.lo=rep.lo+controls[5]*rep.lo.new_tensor([.2,-.1])
            rep.hi=rep.hi+controls[5]*rep.hi.new_tensor([.1,.3])
    else:
        surface=rep.surface() if isinstance(rep,BoxRep) else rep
        vertex_pattern=torch.sin(torch.arange(len(surface.vertices),device=DEVICE,dtype=surface.vertices.dtype)+.47)
        vertices=surface.vertices+controls[5]*vertex_pattern[:,None]*surface.vertices.new_tensor([.2,.3])
        body.representation.reps=[SurfaceRep(vertices,surface.edges,background=surface.background,conditioned=False)]
    state=system.state
    pattern=torch.sin(torch.arange(len(state.positions),dtype=DTYPE,device=DEVICE)+.31) if base is None else base['support_pattern'].to(controls)
    position_direction=pattern[:,None]*state.positions.new_tensor([.3,.2]) if base is None else base['position_direction'].to(controls)
    state.positions=state.positions+controls[3]*position_direction
    state.supports=state.supports*(1+controls[4]*pattern)
    if surfaceGeometry:
        assert twoBoxes and not shapeControls
        target=ctx.schemeConfig.boundaryProvider.bodies[1]
        surface=target.reps[0].surface()
        target.reps=[SurfaceRep(surface.vertices,surface.edges,background=surface.background,conditioned=False,dtype=torch.float64).to(DEVICE)]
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


@pytest.mark.parametrize('boxes,pressure',[(False,'hydrostatic'),(True,'hydrostatic'),(True,'normal')])
def test_actual_short_trajectory_products(monkeypatch,boxes,pressure,tmp_path):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    control=torch.tensor([0.,0.,.013,0.,0.,0.],device=DEVICE,dtype=DTYPE,requires_grad=True)
    direction=control.new_tensor([.03,-.02,.01,.02,.01,.01])
    base={} if pressure=='normal' else None
    def execute(c):return trajectory(c,boxes=boxes,pressure=pressure,base=base)
    output=execute(control)
    load=torch.cos(torch.arange(output.numel(),device=DEVICE,dtype=DTYPE)*.31)
    reverse=torch.autograd.grad(output,control,load)[0]
    with torch.autograd.forward_ad.dual_level():
        result=execute(torch.autograd.forward_ad.make_dual(control,direction))
        primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
    torch.testing.assert_close(primal,output,rtol=0,atol=0)
    single=DTYPE==torch.float32
    torch.testing.assert_close((reverse.double()*direction.double()).sum(),(load.double()*tangent.double()).sum(),rtol=4e-5 if single else 3e-9,atol=4e-6 if single else 3e-10)
    reference=None
    if single and pressure=='normal':
        # Retained direct FP32 screens fail this unchanged budget on both old
        # and new implementations. Use an independent all-FP64 control at
        # identical rounded fields/coefficients; do not qualify direct FP32 FD.
        source=tmp_path/'normal-reference-input.pt';target=tmp_path/'normal-reference-output.pt'
        torch.save(dict(base=base,control=control.detach().cpu(),direction=direction.cpu()),source)
        env=os.environ|dict(warpSPHCore_PRECISION='float64',BOUNDARIES_TEST_PRECISION='float64',
            WARPSPH_TEST_DEVICE='cpu',WARPSPHCORE_NATIVE_BUILD='cpu',WARPSPHBOUNDARIES_NATIVE_BUILD='cpu')
        if 'WARPSPH_TEST_FP64_REFERENCE_EXTENSIONS' in env:
            env['TORCH_EXTENSIONS_DIR']=env['WARPSPH_TEST_FP64_REFERENCE_EXTENSIONS']
        subprocess.run([sys.executable,'-I',str(Path(__file__).resolve()),str(source),str(target)],env=env,check=True,timeout=600)
        reference=torch.load(target,weights_only=True,map_location=DEVICE)['difference']
    # Independent FP32 step-size screening resolves this fixture at 1e-2;
    # 1e-3 rounds three position components beyond the unchanged error bound.
    eps=1e-2 if single else 1e-4
    # Separate controls plus a combined direction prevent cancellation masking a
    # missing query, support, translation or rotation derivative.
    for idx,d in enumerate((*direction.diag(),direction)):
        with torch.autograd.forward_ad.dual_level():
            result=execute(torch.autograd.forward_ad.make_dual(control,d))
            product=torch.autograd.forward_ad.unpack_dual(result).tangent
        if reference is None:
            with torch.no_grad():
                difference=(execute(control+eps*d)-execute(control-eps*d))/(2*eps)
        else:difference=reference[idx]
        torch.testing.assert_close(product.double(),difference.double(),rtol=4e-3 if single else 3e-7,atol=4e-5 if single else 3e-9)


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


@pytest.mark.parametrize('per_body',[False,True,'both'])
@pytest.mark.parametrize('approach_only',[False,True])
@pytest.mark.parametrize('inviscid',[False,True])
@pytest.mark.parametrize('fixed_coefficients',[False,True])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_production_wall_viscosity_contract(per_body,approach_only,inviscid,fixed_coefficients,precision):
    """Actual delta-SPH closure: SDF normal, not integrated-gradient normal.

    Geometry outputs are independent live controls here. Production geometry and
    pose products are covered by the real trajectory fixtures above.
    """
    from types import SimpleNamespace as NS
    from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
    from warpSPH.configurations.region import BCType
    from warpSPHCore import KernelFunctions
    from warpSPHBoundaries.scene.viscosity import lap_factor
    from warpSPH.modules.analyticBoundary.wallTerms import viscousPrefactor
    dtype=getattr(torch,precision)
    audit=NoDouble if dtype==torch.float32 else nullcontext
    def tensor(x):return torch.tensor(x,device=DEVICE,dtype=dtype)
    rho=tensor([.97,1.03,.99,1.01])
    v=tensor([[.13,-.27],[.3,.11],[-.4,.2],[.07,.19]])
    normals=tensor([[.6,.8],[-.8,.6],[1.,0.],[0.,1.]])
    lap=tensor([[.1,.2,0.,.4],[.2,.1,.3,0.],[.1,.4,.2,.3]])
    body=torch.sin(torch.arange(24,device=DEVICE,dtype=dtype)).reshape(3,4,2)*.07
    values=(rho,v,normals,lap,body)
    if not fixed_coefficients:values=(*values,tensor(.125),tensor(.93))
    cfg=NS(kernel=KernelFunctions.Wendland2)
    sc=NS(fluid=NS(restDensity=1.,fixedSoundSpeed=32.),
          diffusionParams=NS(inviscid=inviscid,inviscidAlpha=.01,viscidNu=.003,approachOnly=approach_only))
    bodies=[NS(kind=k) for k in [BCType.freeSlip,BCType.noSlip,BCType.zeros]]
    sc.rigidBodies=bodies
    def evaluate(args):
        density,velocity,normal,integral,body_velocity,h,packing=(*args,.125,.93) if fixed_coefficients else args
        def signed_distance(x,body):
            return x[:,0]*0,normal,torch.ones(len(x),device=DEVICE,dtype=torch.bool)
        sc.boundaryProvider=NS(rigidBodies=bodies,signed_distance=signed_distance)
        kinds=torch.tensor([0,1,0,2],device=DEVICE,dtype=torch.int32) if per_body=='both' else torch.zeros(len(density),device=DEVICE,dtype=torch.int32)
        state=NS(velocities=velocity,densities=density,positions=torch.zeros_like(velocity),kinds=kinds)
        wall=NS(support=h,agg=NS(out={'lap':integral}),kin=NS(velocity=body_velocity),wm=packing)
        if per_body=='both':
            total,parts=computeWallViscosity(state,cfg,sc,wall,returnParts=True)
            # Independent consumers give both outputs nontrivial cotangents.
            return torch.cat((total[None],parts))
        return computeWallViscosity(state,cfg,sc,wall,perBody=per_body)
    def reference(args):
        density,velocity,normal,integral,body_velocity,h,packing=(*args,.125,.93) if fixed_coefficients else args
        # Independent original mirror formula and reference H^-2 scaling.
        coefficient=viscousPrefactor(sc,cfg,1.)*(h if inviscid else 1)
        dl=lap_factor(1.,'w2')/h**2*integral
        parts=[]
        for bi in range(3):
            relative=velocity-(body_velocity[bi] if bi!=2 else torch.zeros_like(velocity))
            if bi==0:
                speed=(relative*normal).sum(1,keepdim=True)
                if approach_only:speed=speed.clamp_max(0)
                relative=speed*normal
            parts.append((-coefficient*packing*dl[bi]/(4*density))[:,None]*relative)
        result=torch.stack(parts)
        if per_body=='both':
            result=torch.where(torch.tensor([True,False,True,False],device=DEVICE)[None,:,None],result,0)
            return torch.cat((result.sum(0)[None],result))
        return result if per_body else result.sum(0)
    controls=tuple(x.clone().requires_grad_() for x in values)
    directions=tuple(torch.cos(torch.arange(x.numel(),device=DEVICE,dtype=dtype)+.3).reshape_as(x)*.03 for x in values)
    with audit():output=evaluate(controls)
    torch.testing.assert_close(output.double(),reference(tuple(x.double() for x in values)),rtol=4e-6 if dtype==torch.float32 else 3e-14,atol=4e-8 if dtype==torch.float32 else 2e-16)
    load=torch.cos(torch.arange(output.numel(),device=DEVICE,dtype=dtype)*.31).reshape_as(output)
    with audit():reverse=torch.autograd.grad(output,controls,load)
    for selected in [*range(len(values)),None]:
        direction=tuple(x if selected is None or i==selected else torch.zeros_like(x) for i,x in enumerate(directions))
        with torch.autograd.forward_ad.dual_level(),audit():
            result=evaluate(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(controls,direction)))
            primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
        torch.testing.assert_close(primal,output,rtol=0,atol=0)
        torch.testing.assert_close(sum((r.double()*d.double()).sum() for r,d in zip(reverse,direction)),
                                   (load.double()*tangent.double()).sum(),rtol=4e-5 if dtype==torch.float32 else 3e-14,atol=4e-6 if dtype==torch.float32 else 2e-16)
        eps=1e-5
        difference=(reference(tuple(x.double()+eps*d.double() for x,d in zip(values,direction)))-
                    reference(tuple(x.double()-eps*d.double() for x,d in zip(values,direction))))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3 if dtype==torch.float32 else 3e-7,atol=4e-5 if dtype==torch.float32 else 3e-9)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA replay fixture')
def test_fp32_wall_viscosity_changed_input_graph():
    """Selected no-slip graph; free-slip retains its existing coverage guard."""
    from types import SimpleNamespace as NS
    from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
    from warpSPH.configurations.region import BCType
    from warpSPHCore import KernelFunctions
    cfg=NS(kernel=KernelFunctions.Wendland2)
    sc=NS(fluid=NS(restDensity=1.,fixedSoundSpeed=32.),
          diffusionParams=NS(inviscid=True,inviscidAlpha=.01,approachOnly=False))
    sc.rigidBodies=[NS(kind=BCType.noSlip)]
    sc.boundaryProvider=NS(rigidBodies=sc.rigidBodies)
    def tensor(x):return torch.tensor(x,device=DEVICE,dtype=torch.float32)
    state=NS(velocities=tensor([[.1,-.2],[.3,.4]]),densities=tensor([.97,1.03]),
             positions=tensor([[0.,0.],[.1,.1]]),kinds=torch.zeros(2,device=DEVICE,dtype=torch.int32))
    wall=NS(support=tensor(.125),wm=tensor(.93),agg=NS(out={'lap':tensor([[.1,.2]])}),
            kin=NS(velocity=tensor([[[.03,.02],[-.01,.04]]])))
    def evaluate():return computeWallViscosity(state,cfg,sc,wall,returnParts=True)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):result=evaluate()
    with torch.no_grad():
        state.velocities.add_(.07);state.densities.mul_(1.02)
        wall.agg.out['lap'].mul_(.8);wall.kin.velocity.add_(.02)
        wall.support.mul_(1.1);wall.wm.mul_(.9)
    graph.replay()
    torch.testing.assert_close(result,evaluate(),rtol=0,atol=0)
    from warpSPHBoundaries.scene.viscosity import lap_factor
    from warpSPH.modules.analyticBoundary.wallTerms import viscousPrefactor
    h=wall.support.double()
    expected=(-viscousPrefactor(sc,cfg,1.)*h*wall.wm.double()*lap_factor(1.,'w2')/h.square()*
              wall.agg.out['lap'].double()/state.densities.double()/4)[...,None]*(state.velocities.double()[None]-wall.kin.velocity.double())
    torch.testing.assert_close(result[1].double(),expected,rtol=4e-6,atol=4e-8)
    torch.testing.assert_close(result[0],result[1].sum(0),rtol=0,atol=0)


def test_wall_viscosity_coverage_guard_survives_fp32_underflow():
    """A mixed tiny channel must not disappear before the coverage decision."""
    from types import SimpleNamespace as NS
    from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
    from warpSPH.configurations.region import BCType
    from warpSPHCore import KernelFunctions
    v=torch.zeros((1,2),device=DEVICE,dtype=torch.float32)
    body=NS(kind=BCType.freeSlip)
    def signed_distance(x,body):
        return x[:,0],torch.zeros_like(x),torch.zeros(1,device=DEVICE,dtype=torch.bool)
    sc=NS(fluid=NS(restDensity=1.,fixedSoundSpeed=32.),
          diffusionParams=NS(inviscid=True,inviscidAlpha=.01,approachOnly=False),
          rigidBodies=[body],boundaryProvider=NS(rigidBodies=[body],signed_distance=signed_distance))
    state=NS(velocities=v,densities=v.new_ones(1),positions=v,
             kinds=torch.zeros(1,device=DEVICE,dtype=torch.int32))
    wall=NS(support=.125,wm=1.,kin=NS(velocity=v[None]),
            agg=NS(out={'lap':torch.tensor([[1e-300]],device=DEVICE,dtype=torch.float64)}))
    with pytest.raises(ValueError,match='covered analytic surface normal'):
        computeWallViscosity(state,NS(kernel=KernelFunctions.Wendland2),sc,wall)
    wall.agg.out['lap'].zero_()
    torch.testing.assert_close(computeWallViscosity(state,NS(kernel=KernelFunctions.Wendland2),sc,wall),v,rtol=0,atol=0)


def test_near_mask_has_logical_storage_and_same_selected_products(monkeypatch):
    from warpSPH.modules.analyticBoundary import wallTerms
    original=wallTerms._evaluateWall
    masks=[]
    def checked(*args,**kwargs):
        wall=original(*args,**kwargs)
        assert wall.near.dtype==torch.bool
        assert torch.equal(wall.near,wall.lam.sum(0)>1e-9)
        masks.append(wall.near)
        return wall
    monkeypatch.setattr(wallTerms,'_evaluateWall',checked)
    trajectory(torch.tensor([0.,0.,.013,0.,0.,0.],device=DEVICE,dtype=DTYPE),steps=1)
    assert masks
    # Logical storage keeps arithmetic promotion at each existing consumer.
    # In particular, 0 * NaN remains NaN rather than being hidden by selection.
    mask=torch.tensor([False,True,False,True],device=DEVICE)
    value=torch.tensor([.3,-.4,.2,.7],device=DEVICE,dtype=DTYPE,requires_grad=True)
    direction=value.new_tensor([.02,-.03,.04,.01])
    logical=value*mask
    previous=value*mask.to(torch.float64)
    torch.testing.assert_close(logical.double(),previous,rtol=0,atol=0)
    load=value.new_tensor([.7,.5,-.2,.3])
    reverse=torch.autograd.grad(logical,value,load)[0]
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(value,direction)*mask
        primal,tangent=torch.autograd.forward_ad.unpack_dual(dual)
    torch.testing.assert_close(primal,logical,rtol=0,atol=0)
    torch.testing.assert_close((reverse*direction).sum(),(load*tangent).sum(),rtol=0,atol=0)
    eps=1e-4
    difference=((value.detach().double()+eps*direction.double())*mask.double()-(value.detach().double()-eps*direction.double())*mask.double())/(2*eps)
    torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)
    invalid=value.detach().clone();invalid[0]=float('nan')
    assert (invalid*mask)[0].isnan()


def test_fp32_body_binding_keeps_live_controls():
    from types import SimpleNamespace as NS
    from warpSPH.boundary.provider import bindBodies
    def evaluate(control):
        body=NS()
        rb=NS(representation=body,centerOfMass=control[:2],orientation=control[2],linearVelocity=control[3:5],angularVelocity=control[5])
        bindBodies(NS(),[rb],dtype=torch.float32)
        return torch.cat((body.center,torch.stack((body.angle,*body._cs)),body.linearVelocity,body.angularVelocity[None],body.linearAcceleration,body.angularAcceleration[None]))
    c=torch.tensor([.2,.3,.13,.02,-.03,.01],device=DEVICE,dtype=torch.float32,requires_grad=True)
    d=c.new_tensor([.02,-.01,.03,.01,.04,-.02])
    with NoDouble():out=evaluate(c);g=torch.autograd.grad(out.sum(),c)[0]
    with torch.autograd.forward_ad.dual_level(),NoDouble():
        primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(torch.autograd.forward_ad.make_dual(c,d)))
    torch.testing.assert_close(primal,out,rtol=0,atol=0)
    torch.testing.assert_close((g*d).sum(),tangent.sum(),rtol=4e-5,atol=4e-6)
    # Independent FP64 reference formula for the binding, without invoking it.
    def oracle(v):return torch.cat((v[:2],torch.stack((v[2],v[2].cos(),v[2].sin())),v[3:5],v[5:6],v.new_zeros(3)))
    eps=1e-5;difference=(oracle(c.detach().double()+eps*d.double())-oracle(c.detach().double()-eps*d.double()))/(2*eps)
    torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)


@pytest.mark.parametrize('batched_gravity',[False,True])
def test_fp32_hydrostatic_field_independent_products(batched_gravity):
    from warpSPH.modules.analyticBoundary.wallTerms import _wallHydrostaticField
    gravity=torch.tensor([.2,-9.81],device=DEVICE,dtype=torch.float32)
    if batched_gravity:gravity=gravity[None].repeat(3,1)
    acceleration=torch.sin(torch.arange(12,device=DEVICE,dtype=torch.float32)*.2).reshape(2,3,2)*.1
    density=torch.tensor(1.13,device=DEVICE,dtype=torch.float32)
    values=(gravity,acceleration,density)
    controls=tuple(v.clone().requires_grad_() for v in values)
    directions=tuple(torch.cos(torch.arange(v.numel(),device=DEVICE,dtype=v.dtype)+.3).reshape_as(v)*.03 for v in values)
    with NoDouble():out=_wallHydrostaticField(*controls)
    def oracle(values):
        g,a,rho=values;g=g.reshape(-1,2)[0]
        return rho*(g[None,None]-a)
    torch.testing.assert_close(out.double(),oracle(tuple(v.double() for v in values)),rtol=4e-6,atol=4e-8)
    load=torch.cos(torch.arange(out.numel(),device=DEVICE,dtype=out.dtype)*.31).reshape_as(out)
    with NoDouble():reverse=torch.autograd.grad(out,controls,load)
    for selected in [*range(len(values)),None]:
        ds=tuple(d if selected is None or i==selected else torch.zeros_like(d) for i,d in enumerate(directions))
        with torch.autograd.forward_ad.dual_level(),NoDouble():
            primal,tangent=torch.autograd.forward_ad.unpack_dual(_wallHydrostaticField(*(torch.autograd.forward_ad.make_dual(v,d) for v,d in zip(controls,ds))))
        torch.testing.assert_close(primal,out,rtol=0,atol=0)
        torch.testing.assert_close(sum((g.double()*d.double()).sum() for g,d in zip(reverse,ds)),(load.double()*tangent.double()).sum(),rtol=4e-5,atol=4e-6)
        eps=1e-5
        difference=(oracle(tuple(v.double()+eps*d.double() for v,d in zip(values,ds)))-oracle(tuple(v.double()-eps*d.double() for v,d in zip(values,ds))))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)


if __name__=='__main__':
    assert DTYPE==torch.float64 and DEVICE=='cpu'
    inputs=torch.load(sys.argv[1],weights_only=True)
    control=inputs['control'].double();direction=inputs['direction'].double()
    differences=[]
    for d in (*direction.diag(),direction):
        with torch.no_grad():
            plus=trajectory(control+1e-4*d,boxes=True,pressure='normal',base=inputs['base'],shapeControls=inputs.get('shapeControls',True),twoBoxes=inputs.get('twoBoxes',False),surfaceGeometry=inputs.get('surfaceGeometry',False))
            minus=trajectory(control-1e-4*d,boxes=True,pressure='normal',base=inputs['base'],shapeControls=inputs.get('shapeControls',True),twoBoxes=inputs.get('twoBoxes',False),surfaceGeometry=inputs.get('surfaceGeometry',False))
        differences.append((plus-minus)/2e-4)
    torch.save(dict(difference=torch.stack(differences)),sys.argv[2])
