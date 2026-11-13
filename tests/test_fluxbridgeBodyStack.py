"""Two stationary box bodies share every migrated contract in Scene order.

Repeated tiny all-scheme simulation/restart controls deliberately omit video.
"""
from types import SimpleNamespace as NS
import pytest
import torch
import test_fluxbridgeDensity as density
import test_fluxbridgeViscosity as viscosity
from warpSPH.boundary import buildBoundaryProvider, bindBodies
from warpSPH.configurations.region import RegionType, BCType
from warpSPHBoundaries.scene import Body, BoxRep, WallOutput
from warpSPH.modules.analyticBoundary import fluxbridgeDensity as module
from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
from warpSPH.modules.analyticBoundary.wallTerms import evaluateWall, wallLoads, wallPressureAcceleration
from warpSPH.utils.stepDecisions import collectStepDecisions

pytestmark=density.pytestmark
DTYPE, DEVICE, TOL=density.DTYPE,density.DEVICE,density.TOL


def fixture(kernel=density.KernelFunctions.Wendland2):
    state,config,scheme=viscosity.fixture(kernel=kernel)
    first=scheme.rigidBodies[0]
    body=Body(reps=[BoxRep((-.08,-.12),(.08,.12),solid='inside',dtype=DTYPE)],dtype=DTYPE)
    second=NS(representation=body,dynamic=False,centerOfMass=state.positions.new_tensor([.1,-.05]),
              orientation=state.positions.new_tensor(-.19),linearVelocity=state.positions.new_zeros(2),
              angularVelocity=state.positions.new_zeros(()),kind=BCType.noSlip)
    bodies=[first,second]
    scheme.boundaryProvider=buildBoundaryProvider([NS(type=RegionType.Boundary,representation=rb.representation) for rb in bodies],DEVICE)
    scheme.boundaryProvider.rigidBodies=scheme.rigidBodies=bodies
    state.positions=state.positions.new_tensor([[.49,.08],[-.39,.1],[.36,.31],[.015,-.03],[.8,.8]])
    return state,config,scheme


def bind(state,scheme):
    provider=scheme.boundaryProvider
    bindBodies(provider,scheme.rigidBodies,dtype=provider.compute_dtype(state))
    return provider


def wall(state,config,scheme):
    return evaluateWall(scheme.boundaryProvider,state,config,scheme,state.positions.new_tensor([.3,-2.]))


@pytest.mark.parametrize('kernel',[density.KernelFunctions.Wendland2,density.KernelFunctions.Wendland4])
def test_shared_contracts_per_body_units_contacts_loads_and_ownership(kernel,monkeypatch):
    state,config,scheme=fixture(kernel);old=density.legacy(scheme)
    state.supports=state.supports*state.supports.new_tensor([.8,.9,1.,.7,.6])
    expected_density=density.density(state,config,old)
    expected=wall(state,config,old)
    expected_viscosity=computeWallViscosity(state,config,old,support=.35,returnParts=True)
    provider=bind(state,scheme)
    monkeypatch.setattr(provider,'aggregate',lambda *a,**k:pytest.fail('qualified stack used the old full/lean aggregate'))
    actual_density=density.density(state,config,scheme)
    moments=module.momentIntegrals(provider,state,kernel,.35)
    packet=module.laplacianIntegral(provider,state,kernel,.35)
    actual=wall(state,config,scheme)
    steps=provider._fluxbridgeDensity.steps
    assert len(steps)==2 and steps[0] is provider._fluxbridgeDensity.step and steps[0] is not steps[1]
    assert all(s.pair_capacity==4*len(state.positions) for s in steps)
    torch.testing.assert_close(actual_density,expected_density,atol=TOL,rtol=TOL)
    for key in ('lam','G','Cov'):
        assert moments.out[key].shape[0]==2
        torch.testing.assert_close(moments.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    for key in ('lam','G','Cov','cover','tens'):
        torch.testing.assert_close(actual.agg.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    outputs=(WallOutput('m',0,'m1'),WallOutput('a',0,'a1g1'))
    field=state.positions.new_tensor([.2,-.7]).expand(2,len(state.positions),2)
    for key,value in actual.agg.evaluate(outputs,a1=field).items():
        torch.testing.assert_close(value,expected.agg.evaluate(outputs,a1=field)[key],atol=TOL,rtol=TOL)
    for body in (0,1,None):
        a=provider.signed_distance(state.positions,body=body,want_body=True)
        b=old.boundaryProvider.signed_distance(state.positions,body=body,want_body=True)
        for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,atol=0,rtol=0)
    v,parts=computeWallViscosity(state,config,scheme,support=.35,returnParts=True)
    for a,b in zip((v,parts),expected_viscosity):torch.testing.assert_close(a,b,atol=TOL,rtol=TOL)
    torch.testing.assert_close(v,parts.sum(0),atol=TOL,rtol=TOL)
    pressure=state.densities.new_tensor([1.,.7,.4,.8,0.])
    ap=wallPressureAcceleration(actual,pressure,torch.ones_like(pressure),state.densities,perBody=True)
    ep=wallPressureAcceleration(expected,pressure,torch.ones_like(pressure),state.densities,perBody=True)
    centers=torch.stack([rb.centerOfMass for rb in scheme.rigidBodies])
    loads=wallLoads(ap,parts,state.positions,state.masses,centers)
    expected_loads=wallLoads(ep,expected_viscosity[1],state.positions,state.masses,centers)
    torch.testing.assert_close(loads,expected_loads,atol=TOL,rtol=TOL)
    assert all(bool(loads[:,i].abs().sum()>0) for i in range(2))
    from warpSPH.modules.analyticBoundary import noPenetration
    monkeypatch.setattr(noPenetration,'computeGravity',lambda *a:state.positions.new_tensor([.3,-2.]))
    impulse=noPenetration.analyticNoPenShift(provider,state,config,scheme,.1)
    reference=noPenetration.analyticNoPenShift(old.boundaryProvider,state,config,old,.1)
    torch.testing.assert_close(impulse,reference,atol=TOL,rtol=TOL)
    assert impulse.abs().sum()>0
    # Updating every reusable buffer cannot change the owned per-body packet.
    saved={k:v.clone() for k,v in actual.agg.out.items()}
    saved_lap=packet.out['lap'].clone()
    state.positions.add_(.002);wall(state,config,scheme)
    for key in saved:torch.testing.assert_close(actual.agg.out[key],saved[key],atol=0,rtol=0)
    torch.testing.assert_close(packet.out['lap'],saved_lap,atol=0,rtol=0)


@pytest.mark.parametrize('pressure',['hydrostatic','normal'])
def test_query_support_each_pose_field_and_load_products(pressure):
    state,config,scheme=fixture();scheme.analyticWallPressure=pressure;old=density.legacy(scheme)
    x,h,v,rho=state.positions.clone(),state.supports.clone(),state.velocities.clone(),state.densities.clone()
    poses=[(rb.centerOfMass.clone(),rb.orientation.clone()) for rb in scheme.rigidBodies]
    pattern=torch.sin(torch.arange(len(h),device=DEVICE,dtype=DTYPE)+.3)
    direction=x.new_tensor([.03,-.02,.01,.02,-.01,.03,-.01,.02,-.02,.02,-.01,.04,.02])
    def evaluate(c,sc):
        state.positions=x+c[:2];state.supports=h*(1+c[2]*pattern)
        for i,(rb,(center,angle)) in enumerate(zip(scheme.rigidBodies,poses)):
            rb.centerOfMass=center+c[3+3*i:5+3*i];rb.orientation=angle+c[5+3*i]
        state.velocities=v+c[9:11];state.densities=rho*(1+c[11]*pattern)
        result=wall(state,config,sc)
        total,parts=computeWallViscosity(state,config,sc,result,support=.4*(1+c[12]),returnParts=True)
        pressure=wallPressureAcceleration(result,torch.ones_like(rho),torch.ones_like(rho),state.densities,perBody=True)
        centers=torch.stack([rb.centerOfMass for rb in sc.rigidBodies])
        loads=wallLoads(pressure,parts,state.positions,state.masses,centers)
        first=result.agg.evaluate((WallOutput('m',0,'m1'),))['m']
        return torch.cat([result.agg.out[k].flatten() for k in ('lam','G','Cov','cover')]+[first.flatten(),total.flatten(),parts.flatten(),loads.flatten()])
    c=x.new_zeros(13,requires_grad=True);value=evaluate(c,scheme)
    load=torch.sin(torch.arange(value.numel(),device=DEVICE,dtype=DTYPE)*.13)
    saved=value.detach().clone();evaluate(c.detach()+.01*direction,scheme)
    torch.testing.assert_close(value,saved,atol=0,rtol=0)
    reverse=torch.autograd.grad(value,c,load)[0]
    expected=evaluate(c,old);reference=torch.autograd.grad(expected,c,load)[0]
    torch.testing.assert_close(value,expected,atol=TOL,rtol=TOL)
    torch.testing.assert_close(reverse,reference,atol=4*TOL,rtol=4*TOL)
    with torch.autograd.forward_ad.dual_level():
        primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(torch.autograd.forward_ad.make_dual(c,direction),scheme))
    torch.testing.assert_close(primal,value,atol=0,rtol=0)
    torch.testing.assert_close((reverse*direction).sum(),(load*tangent).sum(),atol=TOL,rtol=TOL)
    if DTYPE==torch.float64:
        with torch.no_grad():finite=(evaluate(c+2e-5*direction,old)-evaluate(c-2e-5*direction,old))/4e-5
        torch.testing.assert_close(tangent,finite,atol=3e-7,rtol=3e-6)
    with pytest.raises(NotImplementedError,match='first-order'):
        torch.autograd.grad(evaluate(c,scheme).sum(),c,create_graph=True)


def test_per_body_rebuild_geometry_versions_copy_and_combined_budget(monkeypatch):
    state,config,scheme=fixture();provider=bind(state,scheme)
    module.wallIntegrals(provider,state,config.kernel,.35)
    first,second=provider._fluxbridgeDensity.steps
    # A changed shape rebuilds just that local workspace; moving zero-rate
    # tensor identities or a live static pose must not recompile either box.
    for rb in scheme.rigidBodies:rb.linearVelocity=rb.linearVelocity.clone();rb.angularVelocity=rb.angularVelocity.clone()
    scheme.rigidBodies[1].orientation.add_(.01);bind(state,scheme)
    module.wallIntegrals(provider,state,config.kernel,.35)
    assert provider._fluxbridgeDensity.steps==(first,second)
    provider.bodies[1].reps[0].hi.add_(.002)
    module.wallIntegrals(provider,state,config.kernel,.35)
    assert provider._fluxbridgeDensity.steps[0] is first and provider._fluxbridgeDensity.steps[1] is not second
    state.positions.requires_grad_();packet=module.wallIntegrals(provider,state,config.kernel,.35)
    with torch.no_grad():provider.bodies[1].reps[0].hi.add_(.001)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):
        torch.autograd.grad(packet.out['cover'].sum(),state.positions)
    state.positions=state.positions.detach()
    module.wallIntegrals(provider,state,config.kernel,.35)
    # The combined limit rejects before any body is updated, even when each
    # existing workspace individually fits. It also covers lazy AD companions.
    steps=provider._fluxbridgeDensity.steps
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',sum(step.array_bytes for step in steps)+1)
        for step in steps:m.setattr(step,'update',lambda *a,**k:pytest.fail('updated before combined budget preflight'))
        with pytest.raises(ValueError,match='stack.*budget'):module.wallIntegrals(provider,state,config.kernel,.35)
    # A cold combined budget must reject before allocating either simulation.
    del provider._fluxbridgeDensity
    from warpSPHBoundaries.native.polygon import PolygonEvaluator
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',1)
        m.setattr(PolygonEvaluator,'simulation',lambda *a,**k:pytest.fail('allocated before combined workspace preflight'))
        with pytest.raises(ValueError,match='stack.*budget'):module.wallIntegrals(provider,state,config.kernel,.35)


@pytest.mark.parametrize('scope',['motion','dynamic','shape','conditioned_triangle','periodic','order','over_limit'])
def test_partially_eligible_stack_retains_scene(scope):
    state,config,scheme=fixture();provider=scheme.boundaryProvider;second=scheme.rigidBodies[1]
    if scope=='motion':second.linearVelocity[0]=.1
    if scope=='dynamic':second.dynamic=True
    if scope=='shape':provider.bodies[1].reps[0].hi.requires_grad_()
    if scope=='conditioned_triangle':
        from warpSPHBoundaries.scene import SurfaceRep
        provider.bodies[1].reps=[SurfaceRep.polygon([[-.1,-.1],[.1,-.1],[0.,.1]])]
    if scope=='periodic':provider.bodies[1].periodic=object()
    if scope=='order':provider.rigidBodies=list(reversed(provider.rigidBodies))
    if scope=='over_limit':
        provider.bodies.extend([provider.bodies[1]]*(module.MAX_BODIES-1))
        provider.rigidBodies.extend([second]*(module.MAX_BODIES-1))
    assert module.wallIntegrals(provider,state,config.kernel,.35) is None


@pytest.mark.parametrize('change',['bounds','motion','pose','body_order'])
def test_collected_each_body_status_ownership_and_scope(change):
    state,config,scheme=fixture();provider=bind(state,scheme)
    with collectStepDecisions() as decisions:module.wallIntegrals(provider,state,config.kernel,.35)
    assert len(decisions)==2 and decisions[0].values.data_ptr()!=decisions[1].values.data_ptr()
    assert all(d.redo(d.values.cpu().tolist()) is False for d in decisions)
    second=scheme.rigidBodies[1]
    if change=='bounds':provider.bodies[1].reps[0].hi.add_(.002)
    if change=='motion':second.angularVelocity=second.angularVelocity.clone()
    if change=='pose':second.centerOfMass=second.centerOfMass.clone()
    if change=='body_order':provider.bodies.reverse()
    for d in decisions:
        with pytest.raises(RuntimeError,match='scope changed'):d.redo(d.values.cpu().tolist())


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA fixed-input component replay')
def test_two_body_replay_live_inputs_status_and_recovery(capture_without_device_gc,monkeypatch):
    state,config,scheme=fixture();provider=scheme.boundaryProvider
    def evaluate():return module.wallIntegrals(bind(state,scheme),state,config.kernel,.35)
    for _ in range(3):evaluate()
    graph=torch.cuda.CUDAGraph()
    with collectStepDecisions() as decisions,torch.cuda.graph(graph):captured=evaluate()
    assert len(decisions)==2
    for step in provider._fluxbridgeDensity.steps:
        monkeypatch.setattr(step,'check_status',lambda:pytest.fail('capture read host status'))
    h=state.supports.clone()
    for phase in (0,1,2):
        state.positions.add_(.001);scheme.rigidBodies[1].orientation.add_(.002)
        state.supports.copy_(h*.97)
        if phase==1:state.supports[0]=-1
        graph.replay()
        if phase==1:
            for d in decisions:
                with pytest.raises(ValueError,match='positive supports'):d.redo(d.values.cpu().tolist())
        else:
            for d in decisions:d.redo(d.values.cpu().tolist())
            with collectStepDecisions():expected=evaluate()
            for key in captured.out:torch.testing.assert_close(captured.out[key],expected.out[key],atol=0,rtol=0)


@pytest.mark.parametrize('scheme_name',['deltaSPH','iisph','dfsph','dfsphPredictor','dfsphShift'])
@pytest.mark.parametrize('shifting',[None,False])
def test_two_body_matched_simulation_and_complete_restart(tmp_path,scheme_name,monkeypatch,shifting):
    density.test_matched_short_simulation_and_restart(tmp_path,scheme_name,monkeypatch,shifting,two_boxes=True)


def test_second_body_failure_survives_later_successful_updates(monkeypatch):
    state,config,scheme=fixture();provider=bind(state,scheme)
    module.wallIntegrals(provider,state,config.kernel,.35)
    first,second=provider._fluxbridgeDensity.steps
    update=second.update;count=0
    def fail_once(positions,supports):
        nonlocal count
        count+=1
        return update(positions,-supports if count==1 else supports)
    monkeypatch.setattr(second,'update',fail_once)
    with collectStepDecisions() as decisions:
        module.wallIntegrals(provider,state,config.kernel,.35)
        module.wallIntegrals(provider,state,config.kernel,.35)
    assert len(decisions)==4
    assert decisions[0].redo(decisions[0].values.cpu().tolist()) is False
    with pytest.raises(ValueError,match='positive supports'):decisions[1].redo(decisions[1].values.cpu().tolist())
    assert decisions[2].redo(decisions[2].values.cpu().tolist()) is False
    assert decisions[3].redo(decisions[3].values.cpu().tolist()) is False


@pytest.mark.parametrize('pressure',['hydrostatic','normal'])
def test_two_body_actual_fixed_shape_trajectory_products(pressure,monkeypatch,tmp_path):
    from test_fluxbridgeMoments import test_actual_fixed_shape_trajectory_products
    test_actual_fixed_shape_trajectory_products(pressure,monkeypatch,tmp_path,two_boxes=True)
