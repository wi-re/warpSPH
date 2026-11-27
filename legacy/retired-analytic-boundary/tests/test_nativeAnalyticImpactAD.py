"""Active-contact, moving-body products and full delta-SPH continuation.

Repeated tiny two/four-step numerical controls intentionally omit video.
The default impulse is excluded from booked pressure/viscous reactions.
"""
import os
import sys
import subprocess
import time
from dataclasses import replace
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

pytestmark=pytest.mark.skipif(BACKEND!='native' or backend()!='native',reason='native runtime required')
DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
DTYPE=getattr(torch,os.environ.get('warpSPHCore_PRECISION','float32'))
DT=1e-4


@pytest.fixture(autouse=True)
def native_load_route_receipt(monkeypatch,request):
    """Actual CUDA trajectory tests must exercise the fused native route."""
    import importlib
    module=importlib.import_module('warpSPH.modules.analyticBoundary.pressureLoads')
    original=module.pressureLoads;calls=[]
    def checked(*args,**kwargs):
        calls.append(args[6].shape[0])
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'pressureLoads',checked)
    contact=importlib.import_module('warpSPH.modules.analyticBoundary.contactImpulse')
    original_contact=contact.contactImpulse;contact_calls=[]
    def checked_contact(*args,**kwargs):
        contact_calls.append(args[0].shape[0])
        return original_contact(*args,**kwargs)
    monkeypatch.setattr(contact,'contactImpulse',checked_contact)
    continuity=importlib.import_module('warpSPH.modules.analyticBoundary.continuity')
    original_continuity=continuity.continuity;continuity_calls=[]
    def checked_continuity(*args,**kwargs):
        continuity_calls.append(args[2].shape[0])
        return original_continuity(*args,**kwargs)
    monkeypatch.setattr(continuity,'continuity',checked_continuity)
    mirror=importlib.import_module('warpSPH.modules.analyticBoundary.mirrorStage')
    original_mirror=mirror.mirrorStage;mirror_calls=[]
    def checked_mirror(*args,**kwargs):
        mirror_calls.append(args[0].shape[0])
        return original_mirror(*args,**kwargs)
    monkeypatch.setattr(mirror,'mirrorStage',checked_mirror)
    yield
    qualified=DTYPE==torch.float64 or request.node.callspec.params.get('boxes',False)
    if DEVICE.startswith('cuda') and qualified:
        assert calls, 'Trajectory silently missed the native pressure/load route'
        assert contact_calls, 'Trajectory silently missed the native contact route'
        assert continuity_calls, 'Trajectory silently missed the native wall-continuity route'
        assert mirror_calls, 'Trajectory silently missed the native mirror-stage route'


def controls():
    return torch.tensor([0.,0.,.013,0.,0.,0.,.03,.02,.1],device=DEVICE,dtype=DTYPE)


def initialize_impact(ctx,system,control,dynamic,boxes=False,source=None):
    """Change physical inputs only; keep production closures/stages unchanged."""
    from warpSPHBoundaries.scene.scene import BoxRep,SurfaceRep
    cfg=ctx.schemeConfig
    cfg.analyticWallLoads=True
    assert cfg.mdbcNoPenShiftMode=='impulse'
    body=cfg.boundaryProvider.rigidBodies[0]
    body.dynamic=dynamic
    body.mass=body.centerOfMass.new_tensor(2.)
    body.inertia=body.centerOfMass.new_tensor(.5)
    body.centerOfMass=body.centerOfMass+control[:2]
    body.orientation=body.orientation+control[2]
    body.linearVelocity=body.linearVelocity+control[6:8]
    body.angularVelocity=body.angularVelocity+control[8]
    rep=body.representation.reps[0]
    if boxes:
        assert isinstance(rep,BoxRep)
        rep.lo=rep.lo+control[5]*rep.lo.new_tensor([.2,-.1])
        rep.hi=rep.hi+control[5]*rep.hi.new_tensor([.1,.3])
    else:
        surface=rep.surface() if isinstance(rep,BoxRep) else rep
        pattern=torch.sin(torch.arange(len(surface.vertices),device=DEVICE,dtype=surface.vertices.dtype)+.47)
        vertices=surface.vertices+control[5]*pattern[:,None]*surface.vertices.new_tensor([.2,.3])
        body.representation.reps=[SurfaceRep(vertices,surface.edges,background=surface.background,conditioned=False)]
    state=system.state
    pattern=torch.sin(torch.arange(len(state.positions),device=DEVICE,dtype=DTYPE)+.31)
    bottom=state.positions[:,1]<state.positions[:,1].min()+.2*ctx.config.dx
    if source is not None:
        if 'coefficients' not in source:
            source['coefficients']=dict(position=(pattern[:,None]*state.positions.new_tensor([.3,.2])).cpu(),
                support=pattern.cpu(),bottom=state.positions.new_tensor([0.,-.4*ctx.config.dx]).cpu(),
                velocity=state.velocities.new_tensor([.07,-2.]).cpu(),density=(1.001+.0003*pattern).cpu())
        coefficients={name:v.to(control) for name,v in source['coefficients'].items()}
        state.positions=state.positions+bottom[:,None]*coefficients['bottom']+control[3]*coefficients['position']
        state.supports=state.supports*(1+control[4]*coefficients['support'])
        state.velocities=torch.zeros_like(state.velocities)+coefficients['velocity']
        state.densities=state.densities*coefficients['density']
    else:
        state.positions=state.positions+bottom[:,None]*state.positions.new_tensor([0.,-.4*ctx.config.dx])+control[3]*pattern[:,None]*state.positions.new_tensor([.3,.2])
        state.supports=state.supports*(1+control[4]*pattern)
        state.velocities=torch.zeros_like(state.velocities)+state.velocities.new_tensor([.07,-2.])
        state.densities=state.densities*(1.001+.0003*pattern)
    return body


def impact_trajectory(control,dynamic,base=None,boxes=False):
    spec=CaseSpec(caseName=dambreakCase.name,scheme='deltaSPH',params=dict(dambreakCase.params)).merged(**dambreakCase.defaults).merged(
        device=DEVICE,nx=8,nSteps=2,maxDt=DT,adaptiveDt=False,neighborBackend='native',cudaGraph=False,
        plot=False,video=False,store=False,progress=True,quiet=True,
        params=dict(dambreakCase.params,wallRepresentation='analytic',disableGravity=True))
    with torch.enable_grad():
        ctx=prepareContext(dambreakCase,spec)
        system=dambreakCase.buildSystem(ctx)
        dambreakCase.initialConditions(ctx,system)
    if base is not None:
        # Freeze sampling inputs before live controls enter. The independent
        # all-FP64 reference must start from exactly the same rounded fields.
        rawbody=ctx.schemeConfig.rigidBodies[0]
        if not base:
            base.update(state={name:getattr(system.state,name).detach().cpu().clone()
                for name in ('positions','velocities','supports','masses','densities')},
                body={name:getattr(rawbody,name).detach().cpu().clone()
                for name in ('centerOfMass','orientation','linearVelocity','angularVelocity')},
                support=ctx.schemeConfig._analyticSupport,
                geometry={name:getattr(rawbody.representation.reps[0],name).detach().cpu().clone() for name in ('lo','hi')})
        for name,value in base['state'].items():setattr(system.state,name,value.to(control).clone())
        for name,value in base['body'].items():setattr(rawbody,name,value.to(control).clone())
        ctx.schemeConfig._analyticSupport=base['support']
        for name,value in base['geometry'].items():setattr(rawbody.representation.reps[0],name,value.to(control).clone())
    body=initialize_impact(ctx,system,control,dynamic,boxes=boxes,source=base)
    records=[];masks=[];calls=[]
    def rhs(*args,**kwargs):
        calls.append(1)
        return ctx.stepFunction(*args,**kwargs)
    started=previous=time.perf_counter()
    for step in range(2):
        center,angle=body.centerOfMass,body.orientation
        velocity,omega=body.linearVelocity,body.angularVelocity
        result=ctx.integrator.function(state=system,f=rhs,dt=DT,config=ctx.config,schemeConfig=ctx.schemeConfig)
        assert result.step_status.successful
        system=result.state
        shift,active=system.stepDiagnostics.raw[2]
        assert active.any() and body.load.abs().sum()>0
        assert body.load[:,2].abs().sum()>0
        # Retain each step's values before the next native booking updates load.
        records.extend((body.load.reshape(-1).clone(),shift.reshape(-1).clone()))
        masks.append(active.clone())
        force=body.load.sum(0).to(center)
        newv=velocity+DT*force[:2]/body.mass if dynamic else velocity
        neww=omega+DT*force[2]/body.inertia if dynamic else omega
        torch.testing.assert_close(body.linearVelocity,newv,rtol=1e-6 if DTYPE==torch.float32 else 1e-14,atol=1e-8 if DTYPE==torch.float32 else 1e-16)
        torch.testing.assert_close(body.angularVelocity,neww,rtol=1e-6 if DTYPE==torch.float32 else 1e-14,atol=1e-8 if DTYPE==torch.float32 else 1e-16)
        torch.testing.assert_close(body.centerOfMass,center+DT*newv,rtol=0,atol=0)
        torch.testing.assert_close(body.orientation,angle+DT*neww,rtol=0,atol=0)
        if DEVICE.startswith('cuda'):torch.cuda.synchronize()
        now=time.perf_counter()
        print('analytic impact',dynamic,step+1,'t',system.t,'active',int(active.any(-1).sum()),'step_ms',1000*(now-previous),'wall_s',now-started,flush=True)
        previous=now
    assert len(calls)==4  # Two fresh production RHS evaluations per step.
    state=system.state
    output=torch.cat([state.positions.reshape(-1),state.velocities.reshape(-1),state.densities.reshape(-1),
        body.centerOfMass.reshape(-1),body.orientation.reshape(-1),body.linearVelocity.reshape(-1),body.angularVelocity.reshape(-1),*records])
    return output,torch.stack(masks)


@pytest.mark.parametrize('dynamic',[False,True])
@pytest.mark.parametrize('boxes',[False,True])
def test_active_impact_products(dynamic,tmp_path,boxes):
    control=controls().requires_grad_()
    direction=control.new_tensor([.03,-.02,.01,.02,.01,.01,.02,-.01,.03])
    base={}
    output,mask=impact_trajectory(control,dynamic,base,boxes=boxes)
    with torch.no_grad():
        plain,plain_mask=impact_trajectory(control.detach(),dynamic,base,boxes=boxes)
    torch.testing.assert_close(plain,output,rtol=0,atol=0)
    assert torch.equal(mask,plain_mask)
    load=torch.cos(torch.arange(output.numel(),device=DEVICE,dtype=output.dtype)*.31)
    reverse=torch.autograd.grad(output,control,load)[0]
    with torch.autograd.forward_ad.dual_level():
        result,other=impact_trajectory(torch.autograd.forward_ad.make_dual(control,direction),dynamic,base,boxes=boxes)
        primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
    torch.testing.assert_close(primal,output,rtol=0,atol=0)
    assert torch.equal(mask,other)
    single=DTYPE==torch.float32
    torch.testing.assert_close((reverse.double()*direction.double()).sum(),(load.double()*tangent.double()).sum(),rtol=4e-5 if single else 3e-9,atol=4e-6 if single else 3e-10)
    # Direct FP32 differences fail the unchanged budget in retained screening.
    # Compare FP32 products against independent all-FP64 differences at common
    # rounded inputs. This explicitly does not qualify direct FP32 differences.
    reference=None
    if single:
        source=tmp_path/'reference-input.pt';target=tmp_path/'reference-output.pt'
        torch.save(dict(base=base,control=control.detach().cpu(),direction=direction.cpu(),dynamic=dynamic,boxes=boxes),source)
        env=os.environ|dict(warpSPHCore_PRECISION='float64',WARPSPH_TEST_DEVICE='cpu',
            WARPSPHCORE_NATIVE_BUILD='cpu',WARPSPHBOUNDARIES_NATIVE_BUILD='cpu')
        if 'WARPSPH_TEST_FP64_REFERENCE_EXTENSIONS' in env:
            env['TORCH_EXTENSIONS_DIR']=env['WARPSPH_TEST_FP64_REFERENCE_EXTENSIONS']
        subprocess.run([sys.executable,'-I',str(Path(__file__).resolve()),str(source),str(target)],env=env,check=True,timeout=600)
        reference=torch.load(target,weights_only=True,map_location=DEVICE)
    # FP64 step screening resolves small load derivatives at 3e-4; smaller
    # differences amplify primal roundoff without changing the contact branch.
    for idx,d in enumerate((*direction.diag(),direction)):
        with torch.autograd.forward_ad.dual_level():
            result,other=impact_trajectory(torch.autograd.forward_ad.make_dual(control,d),dynamic,base,boxes=boxes)
            product=torch.autograd.forward_ad.unpack_dual(result).tangent
        assert torch.equal(mask,other)
        if single:
            difference=reference['difference'][idx]
            assert torch.equal(mask,reference['mask'])
        else:
            with torch.no_grad():
                plus,mp=impact_trajectory(control+3e-4*d,dynamic,base,boxes=boxes)
                minus,mm=impact_trajectory(control-3e-4*d,dynamic,base,boxes=boxes)
            assert torch.equal(mask,mp) and torch.equal(mask,mm)
            difference=(plus-minus)/6e-4
        torch.testing.assert_close(product.double(),difference.double(),rtol=4e-3 if single else 3e-7,atol=4e-5 if single else 3e-9)


@pytest.mark.parametrize('boxes',[False,True])
def test_impact_pressure_viscous_reactions(monkeypatch,boxes):
    from warpSPH.modules.analyticBoundary import stages
    original=stages.wallLoads
    calls=[]
    def balance(pressure,viscous,x,mass,centers):
        booked=original(pressure,viscous,x,mass,centers)
        for term,acceleration in enumerate((pressure,viscous)):
            fluid=mass.double()[None,:,None]*acceleration.double()
            force=booked[term,:,:2]
            # Exact reduction contract in the booked dtype, separately from the
            # independent FP64 angular-momentum accuracy control below.
            storedFluid=mass.to(booked.dtype)[None,:,None]*acceleration.to(booked.dtype)
            torch.testing.assert_close(force,-storedFluid.sum(1),rtol=0,atol=0)
            # Independent angular-momentum balance about the world origin.
            xyz=torch.nn.functional.pad(x.double(),(0,1))[None].expand(len(force),-1,-1)
            fxyz=torch.nn.functional.pad(fluid,(0,1))
            moment=torch.linalg.cross(xyz,fxyz,dim=-1).sum(1)[:,2]
            lever=torch.linalg.cross(torch.nn.functional.pad(centers.double(),(0,1)),
                torch.nn.functional.pad(force.double(),(0,1)),dim=-1)[:,2]
            if booked.dtype==torch.float64:
                torch.testing.assert_close(booked[term,:,2]+lever,-moment,rtol=1e-12,atol=1e-12)
            else:
                # Standard roundoff envelope for the multiply/subtract/reduce
                # identity; no demand to recover FP64 residual bits.
                eps=torch.finfo(booked.dtype).eps
                gamma=(len(mass)+8)*eps/(1-(len(mass)+8)*eps)
                scale=(xyz[...,:2].abs()*fxyz[...,[1,0]].abs()).sum((1,2))
                scale+=((x.double()[None]-centers.double()[:,None]).abs()*fluid[...,[1,0]].abs()).sum((1,2))
                scale+=(centers.double().abs()*force.double()[...,[1,0]].abs()).sum(1)
                assert torch.all((booked[term,:,2].double()+lever+moment).abs()<=gamma*scale)
        calls.append(booked.detach().clone())
        return booked
    monkeypatch.setattr(stages,'wallLoads',balance)
    import importlib
    module=importlib.import_module('warpSPH.modules.analyticBoundary.pressureLoads')
    fused=module.pressureLoads
    def fused_balance(G,A,P,surface,rho,V,x,mass,centers,threshold):
        result=fused(G,A,P,surface,rho,V,x,mass,centers,threshold)
        acc=module._pressureAccelerationTorch(G,A,P,surface,rho,threshold)
        reference=balance(acc,V,x,mass,centers)
        torch.testing.assert_close(result,reference,
            atol=6e-8 if result.dtype==torch.float32 else 2e-16,
            rtol=2e-6 if result.dtype==torch.float32 else 3e-14)
        return result
    monkeypatch.setattr(module,'pressureLoads',fused_balance)
    impact_trajectory(controls(),True,boxes=boxes)
    assert len(calls)==4 and all(load[1].abs().sum()>0 for load in calls)


@pytest.mark.parametrize('order',['input','morton'])
@pytest.mark.parametrize('boxes',[False,True])
def test_dynamic_impact_complete_restart(tmp_path,order,boxes):
    def initialize(ctx,system):
        dambreakCase.initialConditions(ctx,system)
        initialize_impact(ctx,system,controls(),True,boxes=boxes)
        if order=='input':
            # Input storage need not be sorted by UID. Restoring numerical
            # memory must preserve its axis and the retained list envelope.
            from warpSPH.evaluation.nativeLayout import system_view
            permutation=torch.arange(len(system.state.UIDs)-1,-1,-1,device=DEVICE)
            system.__dict__.update(vars(system_view(system,permutation)))
    case=replace(dambreakCase,name='analytic-impact-checkpoint',initialConditions=initialize)
    def execute(steps,resume=None):
        return run(case,scheme='deltaSPH',device=DEVICE,nx=8,nSteps=steps,maxDt=DT,dt=DT,
            neighborBackend='native',execution='eager',particleOrder=order,
            plot=False,video=False,show=False,quiet=True,progress=True,
            cudaGraph=False,pipelineOutputs=False,store=True,storeMode='states',storeInterval=1,
            exportRoot=str(tmp_path/('resumed' if resume else str(steps))),
            params=dict(wallRepresentation='analytic',disableGravity=True,targetDt=DT),
            **(dict(resumeFrom=str(resume),resumeStepOffset=2) if resume else {}))
    full=execute(4);first=execute(2)
    resumed=execute(2,Path(first.exportPath)/'trajectory/finalState.h5')
    assert not full.diverged and not resumed.diverged and full.state.t==resumed.state.t
    for label,r in (('full',full),('first',first),('resumed',resumed)):
        print('impact restart',order,label,'wall_s',r.wallTime,'step_ms',r.series('stepTime_ms').tolist(),flush=True)
        if label!='resumed':assert max(r.series('nopenshiftNActive'))>0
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
    a=full.ctx.schemeConfig.rigidBodies[0];b=resumed.ctx.schemeConfig.rigidBodies[0]
    assert a.dynamic and b.dynamic and a.load.abs().sum()>0
    for name in ('centerOfMass','orientation','linearVelocity','angularVelocity','load','mass','inertia'):
        identical(getattr(a,name),getattr(b,name))
    if order=='input':
        # Older particle-only checkpoints cannot reconstruct moving body state.
        import h5py
        checkpoint=Path(first.exportPath)/'trajectory/finalState.h5'
        with h5py.File(checkpoint,'r+') as f:del f['nativeMemory']
        with pytest.raises(ValueError,match='requires persisted native numerical memory'):
            execute(2,checkpoint)


if __name__=='__main__':
    assert DTYPE==torch.float64 and DEVICE=='cpu'
    inputs=torch.load(sys.argv[1],weights_only=True)
    control=inputs['control'].double();direction=inputs['direction'].double()
    differences=[];masks=[]
    for d in (*direction.diag(),direction):
        with torch.no_grad():
            plus,mp=impact_trajectory(control+3e-4*d,inputs['dynamic'],inputs['base'],boxes=inputs['boxes'])
            minus,mm=impact_trajectory(control-3e-4*d,inputs['dynamic'],inputs['base'],boxes=inputs['boxes'])
        assert torch.equal(mp,mm)
        differences.append((plus-minus)/6e-4);masks.append(mp)
    assert all(torch.equal(mask,masks[0]) for mask in masks)
    torch.save(dict(difference=torch.stack(differences),mask=masks[0]),sys.argv[2])
