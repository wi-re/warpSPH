"""Bounded shared static-body group; all schemes retain their physical admission."""
from copy import copy
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
import torch
import test_fluxbridgeBodyStack as stack
import test_fluxbridgeDensity as density
from warpSPH.boundary import buildBoundaryProvider
from warpSPH.configurations.region import RegionType,BCType,ParticleRegion
from warpSPHBoundaries.scene import Body,BoxRep
from warpSPH.modules.analyticBoundary import fluxbridgeDensity as module
from warpSPH.modules.analyticBoundary.wallTerms import wallLoads
from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity

pytestmark=stack.pytestmark
DTYPE,DEVICE,TOL=stack.DTYPE,stack.DEVICE,stack.TOL


def fixture(count=3):
    state,config,scheme=stack.fixture()
    bodies=list(scheme.rigidBodies)
    for i in range(count-2):
        # Distinct body instances and frames, including a third contributing
        # body. Farther bodies remain outside support but keep output/load axes.
        body=Body(reps=[BoxRep((-.04,-.05),(.04,.05),dtype=DTYPE)],dtype=DTYPE)
        rb=copy(bodies[1]);rb.representation=body
        rb.centerOfMass=state.positions.new_tensor([.24+.7*i,-.12+.3*i]);rb.orientation=state.positions.new_tensor(.1*i)
        rb.linearVelocity=state.positions.new_zeros(2);rb.angularVelocity=state.positions.new_zeros(())
        rb.kind=(BCType.freeSlip,BCType.noSlip,BCType.zeros)[i%3]
        bodies.append(rb)
    scheme.boundaryProvider=buildBoundaryProvider([NS(type=RegionType.Boundary,representation=rb.representation) for rb in bodies],DEVICE)
    scheme.boundaryProvider.rigidBodies=scheme.rigidBodies=bodies
    return state,config,scheme


@pytest.mark.parametrize('count',[3,64])
def test_complete_descriptor_group_values_masks_load_order_and_reuse(count,monkeypatch):
    state,config,scheme=fixture(count);old=density.legacy(scheme)
    expected=stack.wall(state,config,old)
    ev=computeWallViscosity(state,config,old,support=.35,returnParts=True)
    expected_density=density.density(state,config,old)
    provider=stack.bind(state,scheme)
    monkeypatch.setattr(provider,'aggregate',lambda *a,**k:pytest.fail('eligible static group called old aggregate'))
    actual=stack.wall(state,config,scheme)
    steps=provider._fluxbridgeDensity.steps
    assert len(steps)==count and len({id(step) for step in steps})==count
    for key in ('lam','G','Cov','cover','tens'):
        assert actual.agg.out[key].shape[0]==count
        torch.testing.assert_close(actual.agg.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    assert actual.agg.out['lam'][2].abs().sum()>0
    torch.testing.assert_close(density.density(state,config,scheme),expected_density,atol=TOL,rtol=TOL)
    v,parts=computeWallViscosity(state,config,scheme,support=.35,returnParts=True)
    for a,b in zip((v,parts),ev):torch.testing.assert_close(a,b,atol=TOL,rtol=TOL)
    torch.testing.assert_close(parts.sum(0),v,atol=TOL,rtol=TOL)
    zero=torch.zeros_like(parts);centers=torch.stack([rb.centerOfMass for rb in scheme.rigidBodies])
    torch.testing.assert_close(wallLoads(zero,parts,state.positions,state.masses,centers),wallLoads(zero,ev[1],state.positions,state.masses,centers),atol=TOL,rtol=TOL)
    state.positions.add_(.001);stack.wall(state,config,scheme)
    assert provider._fluxbridgeDensity.steps==steps
    provider.bodies[-1].reps[0].hi.add_(.001);stack.wall(state,config,scheme)
    assert all(a is b for a,b in zip(provider._fluxbridgeDensity.steps[:-1],steps[:-1]))
    assert provider._fluxbridgeDensity.steps[-1] is not steps[-1]


def test_third_body_query_support_pose_products_and_failure_budget(monkeypatch):
    from warpSPH.utils.stepDecisions import collectStepDecisions
    state,config,scheme=fixture();old=density.legacy(scheme)
    x,h=state.positions.clone(),state.supports.clone();body=scheme.rigidBodies[-1]
    center,angle=body.centerOfMass.clone(),body.orientation.clone()
    direction=x.new_tensor([.03,-.02,.01,.02,-.01,.03])
    def evaluate(c,sc):
        state.positions=x+c[:2];state.supports=h*(1+c[2])
        body.centerOfMass=center+c[3:5];body.orientation=angle+c[5]
        packet=stack.wall(state,config,sc)
        return torch.cat([packet.agg.out[k].flatten() for k in ('lam','G','Cov','cover')])
    c=x.new_zeros(6,requires_grad=True);value=evaluate(c,scheme)
    load=torch.sin(torch.arange(value.numel(),device=DEVICE,dtype=DTYPE)*.13)
    reverse=torch.autograd.grad(value,c,load)[0]
    reference=evaluate(c,old);rv=torch.autograd.grad(reference,c,load)[0]
    torch.testing.assert_close(value,reference,atol=TOL,rtol=TOL)
    torch.testing.assert_close(reverse,rv,atol=TOL,rtol=TOL)
    with torch.autograd.forward_ad.dual_level():
        primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(torch.autograd.forward_ad.make_dual(c,direction),scheme))
    torch.testing.assert_close(primal,value,atol=0,rtol=0)
    torch.testing.assert_close((reverse*direction).sum(),(load*tangent).sum(),atol=TOL,rtol=TOL)
    if DTYPE==torch.float64:
        with torch.no_grad():difference=(evaluate(c+2e-5*direction,old)-evaluate(c-2e-5*direction,old))/4e-5
        torch.testing.assert_close(tangent,difference,atol=3e-7,rtol=3e-6)
    provider=stack.bind(state,scheme)
    with collectStepDecisions() as decisions:module.wallIntegrals(provider,state,config.kernel,.35)
    assert len(decisions)==3
    body.orientation=body.orientation.clone()
    for d in decisions:
        with pytest.raises(RuntimeError,match='scope changed'):d.redo(d.values.cpu().tolist())
    # No per-body update may begin if the complete descriptor group exceeds
    # the shared active workspace/snapshot budget.
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',sum(s.array_bytes for s in provider._fluxbridgeDensity.steps)+1)
        for step in provider._fluxbridgeDensity.steps:m.setattr(step,'update',lambda *a,**k:pytest.fail('partial update before stack preflight'))
        with pytest.raises(ValueError,match='budget'):module.wallIntegrals(provider,state,config.kernel,.35)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA fixed-input group replay')
def test_third_body_group_replay_and_stale_scope(capture_without_device_gc):
    from warpSPH.utils.stepDecisions import collectStepDecisions
    state,config,scheme=fixture();provider=scheme.boundaryProvider
    def execute():return module.wallIntegrals(stack.bind(state,scheme),state,config.kernel,.35)
    for _ in range(3):execute()
    graph=torch.cuda.CUDAGraph()
    with collectStepDecisions() as decisions,torch.cuda.graph(graph):captured=execute()
    assert len(decisions)==3
    state.positions.add_(.001);scheme.rigidBodies[2].orientation.add_(.003)
    graph.replay()
    for d in decisions:d.redo(d.values.cpu().tolist())
    expected=execute()
    for key in captured.out:torch.testing.assert_close(captured.out[key],expected.out[key],atol=0,rtol=0)
    scheme.rigidBodies[2].orientation=scheme.rigidBodies[2].orientation.clone()
    with pytest.raises(RuntimeError,match='scope changed'):decisions[0].redo(decisions[0].values.cpu().tolist())


def third_body_case():
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPH.rigidBody.build import buildAnalyticRigidBody
    from warpSPH.boundary import buildBoundaryProvider
    from warpSPH.evaluation import AllParticles
    def build(ctx):
        system=dambreakCase.buildSystem(ctx)
        sc=ctx.schemeConfig
        body=Body(center=(-1.,.25),angle=.07,reps=[BoxRep((-.08,-.07),(.08,.07),dtype=ctx.dtype)],dtype=ctx.dtype)
        region=ParticleRegion(type=RegionType.Boundary,representation=body,sdf=AllParticles(),kind=BCType.noSlip,particles=None)
        sc.regions.append(region)
        rigid=list(sc.rigidBodies)+[buildAnalyticRigidBody(region,2,system.state,sc.fluid.restDensity)]
        provider=buildBoundaryProvider(sc.regions,ctx.device)
        provider.rigidBodies=sc.rigidBodies=rigid;sc.boundaryProvider=provider
        # Projection initialization retained the old provider in its system.
        # Refresh those existing bindings rather than changing scheme policy.
        if getattr(system,'analyticBoundaryProvider',None) is not None:system.analyticBoundaryProvider=provider
        if getattr(system,'contactBoundaryProvider',None) is not None:system.contactBoundaryProvider=provider
        ctx.config.rigidBodies=rigid
        return system
    return replace(dambreakCase,name='fluxbridge-static-three-bodies',buildSystem=build)


@pytest.mark.parametrize('scheme_name',['deltaSPH','iisph','dfsph','dfsphPredictor','dfsphShift'])
@pytest.mark.parametrize('shifting',[None,False])
def test_three_body_matched_simulation_and_complete_restart(tmp_path,scheme_name,monkeypatch,shifting):
    # Reuse the same full fields/history/body assertion matrix, changing only
    # the constructed case and the expected body count.
    density.test_matched_short_simulation_and_restart(tmp_path,scheme_name,monkeypatch,shifting,two_boxes=True,
        case_override=third_body_case(),expected_bodies=3)


@pytest.mark.parametrize('scheme_name',['iisph','dfsph','dfsphPredictor','dfsphShift'])
def test_projection_motion_admission_is_retained(scheme_name,monkeypatch,tmp_path):
    from warpSPH.runner import run
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    def initialize(ctx,system):
        dambreakCase.initialConditions(ctx,system)
        ctx.schemeConfig.rigidBodies[0].linearVelocity[0]=.1
        # The shared projection initializer owns this explicit physical guard.
        from warpSPH.caseUtils.projection import initializeProjectionDensity
        initializeProjectionDensity(ctx,system)
    case=replace(dambreakCase,name='static-projection-admission',initialConditions=initialize)
    with pytest.raises(NotImplementedError,match='static bodies only'):
        run(case,scheme=scheme_name,device=DEVICE,nx=8,nSteps=1,dt=1e-4,maxDt=1e-4,adaptiveDt=False,
            neighborBackend='native',execution='eager',cudaGraph=False,plot=False,video=False,show=False,quiet=True,
            progress=True,store=False,pipelineOutputs=False,params=dict(wallRepresentation='analytic'))
