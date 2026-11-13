"""Shared mirror-viscosity port, with unchanged closures and live controls.

Repeated tiny trajectory controls deliberately omit video.
"""
from types import SimpleNamespace as NS
import pytest
import torch
import test_fluxbridgeDensity as fixtures
from warpSPH.boundary import bindBodies
from warpSPH.configurations.region import BCType
from warpSPH.modules.analyticBoundary import fluxbridgeDensity as module
from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
from warpSPH.modules.analyticBoundary.wallTerms import evaluateWall,wallLoads
from warpSPH.utils.stepDecisions import collectStepDecisions
pytestmark=fixtures.pytestmark
DTYPE,DEVICE,TOL=fixtures.DTYPE,fixtures.DEVICE,fixtures.TOL


def fixture(kind=BCType.freeSlip,inviscid=False,kernel=fixtures.KernelFunctions.Wendland2):
    state,config,scheme=fixtures.fixture(kernel=kernel)
    rb=scheme.rigidBodies[0];rb.kind=kind
    state.velocities=state.positions.new_tensor([[.2,-.1],[-.13,.08],[.07,.02],[.01,.11],[-.1,.2]])
    state.densities=state.supports.new_tensor([2.,2.3,2.7,3.,3.2])
    state.kinds[-1]=1
    scheme.fluid=NS(restDensity=3.7,fixedSoundSpeed=2.)
    scheme.diffusionParams=NS(inviscid=inviscid,viscidNu=.013,inviscidAlpha=.01,approachOnly=False)
    scheme.analyticWallPressure='hydrostatic';scheme._analyticSupport=.35
    return state,config,scheme


def laplacian(state,config,scheme,support=.35):
    provider=scheme.boundaryProvider
    bindBodies(provider,scheme.rigidBodies,dtype=provider.compute_dtype(state))
    return module.laplacianIntegral(provider,state,config.kernel,support)


@pytest.mark.parametrize('kernel',[fixtures.KernelFunctions.Wendland2,fixtures.KernelFunctions.Wendland4])
@pytest.mark.parametrize('inviscid',[False,True])
@pytest.mark.parametrize('kind',[BCType.freeSlip,BCType.noSlip,BCType.zeros])
def test_closure_policy_scaling_mask_parts_loads_and_no_legacy_plans(kind,inviscid,kernel,monkeypatch):
    state,config,scheme=fixture(kind,inviscid,kernel);old=fixtures.legacy(scheme)
    # Unequal query supports retain the existing common-H closure normalization.
    state.supports=state.supports*state.supports.new_tensor([.8,.9,1.,.7,.6])
    for approach in (False,True):
        expected=computeWallViscosity(state,config,old,support=.35,returnParts=True,approachOnly=approach)
        def forbidden(*a,**k):raise AssertionError('qualified viscosity initialized an old aggregate/profile plan')
        from warpSPHBoundaries.native import edge
        with monkeypatch.context() as m:
            m.setattr(scheme.boundaryProvider,'aggregate',forbidden)
            m.setattr(edge,'_plan',forbidden);m.setattr(edge,'build_plan',forbidden);m.setattr(edge,'build_cheb_plan',forbidden)
            actual=computeWallViscosity(state,config,scheme,support=.35,returnParts=True,approachOnly=approach)
            per=computeWallViscosity(state,config,scheme,support=.35,perBody=True,approachOnly=approach)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=TOL,rtol=TOL)
        torch.testing.assert_close(actual[1],per,atol=0,rtol=0)
        torch.testing.assert_close(actual[0],per[0],atol=0,rtol=0)
        assert not actual[0][-1].any()
        centers=scheme.rigidBodies[0].centerOfMass[None]
        zero=torch.zeros_like(actual[1]);masses=state.masses
        torch.testing.assert_close(wallLoads(zero,actual[1],state.positions,masses,centers),wallLoads(zero,expected[1],state.positions,masses,centers),atol=TOL,rtol=TOL)
    # Changing rho0 and particle densities together preserves physical viscosity.
    scheme.fluid.restDensity*=4;state.densities*=4
    scaled=computeWallViscosity(state,config,scheme,support=.35,returnParts=True,approachOnly=approach)
    for a,b in zip(scaled,actual):torch.testing.assert_close(a,b,atol=TOL,rtol=TOL)
    with pytest.raises(ValueError,match='mutually exclusive'):
        computeWallViscosity(state,config,scheme,support=.35,perBody=True,returnParts=True)


def test_delta_same_stage_reuses_physical_laplacian_and_drops_old_profile(monkeypatch):
    state,config,scheme=fixture();old=fixtures.legacy(scheme);provider=scheme.boundaryProvider
    gravity=state.positions.new_tensor([0.,-2.])
    legacywall=evaluateWall(old.boundaryProvider,state,config,old,gravity)
    expected=computeWallViscosity(state,config,old,legacywall,returnParts=True)
    original=provider.aggregate;calls=[]
    def observed(*a,**k):calls.append(k.get('laplacian'));return original(*a,**k)
    monkeypatch.setattr(provider,'aggregate',observed)
    wall=evaluateWall(provider,state,config,scheme,gravity)
    assert wall.agg._fluxbridgePhysicalLap and calls==[False]
    snapshot=wall.agg.out['lap'].clone();workspace=provider._fluxbridgeDensity.step
    fixtures.density(state,config,scheme)
    assert provider._fluxbridgeDensity.step is workspace
    def forbidden(*a,**k):raise AssertionError('same-stage viscosity reevaluated geometry')
    monkeypatch.setattr(module,'laplacianIntegral',forbidden);monkeypatch.setattr(provider,'aggregate',forbidden)
    actual=computeWallViscosity(state,config,scheme,wall,returnParts=True)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=TOL,rtol=TOL)
    torch.testing.assert_close(wall.agg.out['lap'],snapshot,atol=0,rtol=0)


@pytest.mark.parametrize('kind',[BCType.freeSlip,BCType.noSlip])
@pytest.mark.parametrize('with_wall',[False,True])
def test_reverse_forward_products_and_owned_interleaved_snapshot(kind,with_wall):
    state,config,scheme=fixture(kind);old=fixtures.legacy(scheme)
    x,h,v,rho=state.positions.clone(),state.supports.clone(),state.velocities.clone(),state.densities.clone()
    rb=scheme.rigidBodies[0];center,angle=rb.centerOfMass.clone(),rb.orientation.clone()
    pattern=torch.sin(torch.arange(len(h),device=DEVICE,dtype=DTYPE)+.3)
    direction=x.new_tensor([.03,-.02,.01,.02,-.01,.03,.02,-.01,.04,.02])
    def evaluate(c,sc):
        state.positions=x+c[:2];state.supports=h*(1+c[2]*pattern)
        rb.centerOfMass=center+c[3:5];rb.orientation=angle+c[5]
        state.velocities=v+c[6:8];state.densities=rho*(1+c[8]*pattern)
        wall=evaluateWall(sc.boundaryProvider,state,config,sc,torch.zeros_like(x)) if with_wall else None
        total,parts=computeWallViscosity(state,config,sc,wall,support=.4*(1+c[9]),returnParts=True)
        return torch.cat((total.flatten(),parts.flatten()))
    control=x.new_zeros(10,requires_grad=True)
    value=evaluate(control,scheme);load=torch.sin(torch.arange(value.numel(),device=DEVICE,dtype=DTYPE)*.13)
    evaluate(control.detach()+.01*direction,scheme)
    reverse=torch.autograd.grad(value,control,load)[0]
    expected=evaluate(control,old);old_reverse=torch.autograd.grad(expected,control,load)[0]
    torch.testing.assert_close(value,expected,atol=TOL,rtol=TOL)
    torch.testing.assert_close(reverse,old_reverse,atol=4*TOL,rtol=4*TOL)
    with torch.autograd.forward_ad.dual_level():
        primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(torch.autograd.forward_ad.make_dual(control,direction),scheme))
    torch.testing.assert_close(primal,value,atol=0,rtol=0)
    torch.testing.assert_close((reverse*direction).sum(),(tangent*load).sum(),atol=TOL,rtol=TOL)
    if DTYPE==torch.float64:
        with torch.no_grad():finite=(evaluate(control+2e-5*direction,old)-evaluate(control-2e-5*direction,old))/4e-5
        torch.testing.assert_close(tangent,finite,atol=3e-7,rtol=3e-6)
    with pytest.raises(NotImplementedError,match='first-order'):
        torch.autograd.grad(evaluate(control,scheme).sum(),control,create_graph=True)


def test_coverage_uses_owned_pre_narrowing_activity_and_status(monkeypatch):
    state,config,scheme=fixture();provider=scheme.boundaryProvider
    packet=laplacian(state,config,scheme)
    packet.out['lap']=torch.zeros_like(packet.out['lap'])
    packet._fluxbridgeLaplacianActivity=torch.zeros_like(packet._fluxbridgeLaplacianActivity)
    packet._fluxbridgeLaplacianActivity[0,0]=1e-100
    packet._fluxbridgeLaplacianActivity.requires_grad_(False)
    normal=torch.zeros_like(state.positions);normal[:,0]=1
    covered=torch.ones(len(normal),device=DEVICE,dtype=torch.bool);covered[0]=False
    monkeypatch.setattr(provider,'signed_distance',lambda x,body:(None,normal,covered))
    monkeypatch.setattr(module,'laplacianIntegral',lambda *a,**k:packet)
    message='requires a covered analytic surface normal'
    with pytest.raises(ValueError,match=message):computeWallViscosity(state,config,scheme,support=.35)
    # A later successful call cannot erase the first collected failure.
    with collectStepDecisions() as decisions:
        computeWallViscosity(state,config,scheme,support=.35)
        packet._fluxbridgeLaplacianActivity.zero_()
        computeWallViscosity(state,config,scheme,support=.35)
    with pytest.raises(ValueError,match=message):decisions[0].redo(decisions[0].values.cpu().reshape(-1).tolist())
    assert decisions[1].redo(decisions[1].values.cpu().reshape(-1).tolist()) is False
    # Do not use the fluid acceleration mask to suppress geometry validation.
    state.kinds[0]=1;packet._fluxbridgeLaplacianActivity[0,0]=1e-100
    with pytest.raises(ValueError,match=message):computeWallViscosity(state,config,scheme,support=.35)


def test_versions_budget_fallback_and_physical_packet_ownership(monkeypatch):
    state,config,scheme=fixture();state.positions.requires_grad_()
    original_positions=state.positions
    packet=laplacian(state,config,scheme);snapshot=packet.out['lap'].clone();activity=packet._fluxbridgeLaplacianActivity.clone()
    assert not packet._fluxbridgeLaplacianActivity.requires_grad
    state.positions=state.positions+.01;laplacian(state,config,scheme)
    torch.testing.assert_close(packet.out['lap'],snapshot,atol=0,rtol=0)
    torch.testing.assert_close(packet._fluxbridgeLaplacianActivity,activity,atol=0,rtol=0)
    with torch.no_grad():scheme.boundaryProvider.bodies[0].reps[0].hi.add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(packet.out['lap'].sum(),original_positions)
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',1)
        with pytest.raises(ValueError,match='budget'):laplacian(state,config,scheme)
    scheme.rigidBodies[0].dynamic=True
    class ReachedScene(Exception):pass
    monkeypatch.setattr(scheme.boundaryProvider,'aggregate',lambda *a,**k:(_ for _ in ()).throw(ReachedScene()))
    with pytest.raises(ReachedScene):computeWallViscosity(state,config,scheme,support=.35)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA component capture')
def test_component_replay_changed_queries_support_status_and_recovery(capture_without_device_gc):
    state,config,scheme=fixture();provider=scheme.boundaryProvider
    for _ in range(3):computeWallViscosity(state,config,scheme,support=.35)
    x,h=state.positions.clone(),state.supports.clone()
    graph=torch.cuda.CUDAGraph()
    with collectStepDecisions() as decisions:
        with torch.cuda.graph(graph):captured=computeWallViscosity(state,config,scheme,support=.35,returnParts=True)
    assert len(decisions)==2  # One geometry status and one free-slip coverage status.
    def check():
        for d in decisions:d.redo(d.values.cpu().reshape(-1).tolist())
    state.positions.add_(.003);state.supports.mul_(.93);graph.replay();check()
    expected=computeWallViscosity(state,config,scheme,support=.35,returnParts=True)
    for a,b in zip(captured,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
    state.supports[0]=-1;graph.replay()
    with pytest.raises(ValueError,match='positive supports'):check()
    state.positions.copy_(x);state.supports.copy_(h);graph.replay();check()
    expected=computeWallViscosity(state,config,scheme,support=.35,returnParts=True)
    for a,b in zip(captured,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
