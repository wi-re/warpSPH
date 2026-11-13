"""Fixed strict convex SurfaceRep loops preserve Scene's precision/method policy."""
from dataclasses import replace
import numpy as np
import pytest
import torch
import test_fluxbridgeDensity as density
import test_fluxbridgeBodyStack as stack
import test_fluxbridgeViscosity as viscosity
from warpSPHBoundaries.scene import SurfaceRep,BoxRep,WallOutput
from warpSPH.boundary import bindBodies
from warpSPH.modules.analyticBoundary import fluxbridgeDensity as module
from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
from warpSPH.modules.analyticBoundary.wallTerms import wallLoads,wallPressureAcceleration
from warpSPH.utils.stepDecisions import collectStepDecisions

pytestmark=stack.pytestmark
DTYPE,DEVICE,TOL=stack.DTYPE,stack.DEVICE,stack.TOL
requires_fp64=pytest.mark.skipif(DTYPE!=torch.float64,reason='FP32 surface edge arithmetic and FP64 topology need a separate canonical contract')
QUAD=[[-.52,-.38],[.48,-.43],[.53,.36],[-.46,.45]]


def fixture(solid='outside',kernel=density.KernelFunctions.Wendland2,mixed=False,storage=torch.float64,vertices=4):
    state,config,scheme=stack.fixture() if mixed else viscosity.fixture(kernel=kernel)
    config.kernel=kernel
    body=scheme.boundaryProvider.bodies[-1]
    if mixed:
        angle=np.linspace(0,2*np.pi,vertices,endpoint=False)
        points=np.stack((.08*np.cos(angle),.12*np.sin(angle)),axis=1)
        solid='inside'
    elif vertices==4:points=QUAD
    else:
        angle=np.linspace(0,2*np.pi,vertices,endpoint=False)
        points=np.stack((.5*np.cos(angle),.4*np.sin(angle)),axis=1)
    surface=SurfaceRep.polygon(points,solid=solid)
    if storage==torch.float32:surface=SurfaceRep(surface.vertices,surface.edges,background=surface.background,conditioned=False,dtype=storage)
    body.reps=[surface.to(DEVICE)]
    return state,config,scheme


def bind(state,scheme):
    provider=scheme.boundaryProvider
    # This is the existing SurfaceRep contract, even for FP32 particles or
    # explicitly unconditioned FP32 vertex storage. Do not promote a new route.
    assert provider.compute_dtype(state)==torch.float64
    bindBodies(provider,scheme.rigidBodies,dtype=provider.compute_dtype(state))
    return provider


@pytest.mark.parametrize('kernel',[density.KernelFunctions.Wendland2,density.KernelFunctions.Wendland4])
@pytest.mark.parametrize('solid',['inside','outside'])
@pytest.mark.parametrize('mixed',[False,True])
@requires_fp64
def test_shared_fields_units_masks_contact_loads_and_required_profiles(kernel,solid,mixed,monkeypatch):
    state,config,scheme=fixture(solid,kernel,mixed);old=density.legacy(scheme)
    expected=stack.wall(state,config,old);ev=computeWallViscosity(state,config,old,support=.35,returnParts=True)
    expected_density=density.density(state,config,old)
    provider=bind(state,scheme)
    monkeypatch.setattr(provider,'aggregate',lambda *a,**k:pytest.fail('qualified surface used old full/lean aggregate'))
    actual=stack.wall(state,config,scheme);moments=module.momentIntegrals(provider,state,kernel,.35)
    assert all(s.evaluator.dtype==torch.float64 for s in provider._fluxbridgeDensity.steps)
    for body,step in zip(provider.bodies,provider._fluxbridgeDensity.steps):
        count=4 if type(body.reps[0]) is BoxRep else len(body.reps[0].edges)
        assert step.pair_capacity==count*len(state.positions)
    for key in ('lam','G','Cov','cover','tens'):
        assert actual.agg.out[key].dtype==torch.float64
        torch.testing.assert_close(actual.agg.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    for key in moments.out:torch.testing.assert_close(moments.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    torch.testing.assert_close(density.density(state,config,scheme),expected_density,atol=TOL,rtol=TOL)
    outputs=(WallOutput('m',0,'m1'),WallOutput('a',0,'a1g1'))
    field=state.positions.new_tensor([.2,-.7]).expand(len(provider.bodies),len(state.positions),2)
    for key,value in actual.agg.evaluate(outputs,a1=field).items():
        torch.testing.assert_close(value,expected.agg.evaluate(outputs,a1=field)[key],atol=TOL,rtol=TOL)
    axis=state.positions.new_tensor([.3,.7]).expand_as(state.positions)
    torch.testing.assert_close(actual.agg.cone_area(axis,.7),expected.agg.cone_area(axis,.7),atol=0,rtol=0)
    torch.testing.assert_close(actual.agg.dir_extreme(state.velocities[None].expand(len(provider.bodies),-1,-1)),expected.agg.dir_extreme(state.velocities[None].expand(len(provider.bodies),-1,-1)),atol=0,rtol=0)
    for body in [*range(len(provider.bodies)),None]:
        for a,b in zip(provider.signed_distance(state.positions,body=body,want_body=True),old.boundaryProvider.signed_distance(state.positions,body=body,want_body=True)):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
    v,parts=computeWallViscosity(state,config,scheme,support=.35,returnParts=True)
    for a,b in zip((v,parts),ev):torch.testing.assert_close(a,b,atol=TOL,rtol=TOL)
    pressure=state.densities.new_full(state.densities.shape,.7)
    ap=wallPressureAcceleration(actual,pressure,torch.ones_like(pressure),state.densities,perBody=True)
    ep=wallPressureAcceleration(expected,pressure,torch.ones_like(pressure),state.densities,perBody=True)
    centers=torch.stack([rb.centerOfMass for rb in scheme.rigidBodies])
    torch.testing.assert_close(wallLoads(ap,parts,state.positions,state.masses,centers),wallLoads(ep,ev[1],state.positions,state.masses,centers),atol=TOL,rtol=TOL)
    saved={k:v.clone() for k,v in actual.agg.out.items()};state.positions.add_(.001);stack.wall(state,config,scheme)
    for key in saved:torch.testing.assert_close(actual.agg.out[key],saved[key],atol=0,rtol=0)


@pytest.mark.parametrize('storage',[torch.float32,torch.float64])
@pytest.mark.parametrize('vertices',[4,8,64])
@requires_fp64
def test_loop_order_storage_precision_scaling_and_cache(vertices,storage):
    state,config,scheme=fixture(storage=storage,vertices=vertices)
    provider=bind(state,scheme);surface=provider.bodies[0].reps[0]
    # Edge row order is not loop order; preserve the directed cycle rather
    # than assuming consecutive row indices or silently reorienting input.
    surface.edges=surface.edges.flip(0).contiguous()
    value=module.wallIntegrals(provider,state,config.kernel,.35)
    expected=stack.wall(state,config,density.legacy(scheme))
    for key in ('lam','G','Cov','cover'):
        torch.testing.assert_close(value.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    step=provider._fluxbridgeDensity.step
    assert step.evaluator.dtype==torch.float64 and surface.vertices.dtype==storage
    module.wallIntegrals(provider,state,config.kernel,.35);assert provider._fluxbridgeDensity.step is step
    scale=2.0  # Exact in FP32 vertex storage: test units, not a rounded new shape.
    surface.vertices.mul_(scale);state.positions.mul_(scale);state.supports.mul_(scale)
    for rb in scheme.rigidBodies:rb.centerOfMass.mul_(scale)
    bind(state,scheme)
    scaled=module.wallIntegrals(provider,state,config.kernel,.35*scale)
    for key,power in [('lam',0),('G',-1),('Cov',0),('m1',1),('cover',-1),('lap',-2)]:
        torch.testing.assert_close(scaled.out[key],value.out[key]*scale**power,atol=TOL,rtol=TOL)
    assert provider._fluxbridgeDensity.step is not step


@pytest.mark.parametrize('pressure',['hydrostatic','normal'])
@requires_fp64
def test_query_support_pose_products_saved_geometry_and_independent_differences(pressure):
    state,config,scheme=fixture(mixed=True,vertices=8);scheme.analyticWallPressure=pressure;old=density.legacy(scheme)
    x,h=state.positions.clone(),state.supports.clone();rb=scheme.rigidBodies[-1]
    center,angle=rb.centerOfMass.clone(),rb.orientation.clone()
    direction=x.new_tensor([.03,-.02,.01,.02,-.01,.03]);pattern=torch.sin(torch.arange(len(h),device=DEVICE,dtype=DTYPE)+.3)
    def evaluate(c,sc):
        state.positions=x+c[:2];state.supports=h*(1+c[2]*pattern)
        rb.centerOfMass=center+c[3:5];rb.orientation=angle+c[5]
        packet=stack.wall(state,config,sc)
        v,parts=computeWallViscosity(state,config,sc,packet,support=.35,returnParts=True)
        p=state.densities.new_full(state.densities.shape,.7)
        ap=wallPressureAcceleration(packet,p,torch.ones_like(p),state.densities,perBody=True)
        centers=torch.stack([b.centerOfMass for b in sc.rigidBodies])
        loads=wallLoads(ap,parts,state.positions,state.masses,centers)
        return torch.cat([packet.agg.out[k].flatten() for k in ('lam','G','Cov','cover')]+[packet.A.flatten(),ap.flatten(),v.flatten(),parts.flatten(),loads.flatten()])
    c=x.new_zeros(6,requires_grad=True);value=evaluate(c,scheme)
    load=torch.sin(torch.arange(value.numel(),device=DEVICE,dtype=value.dtype)*.13)
    saved=value.detach().clone();evaluate(c.detach()+.01*direction,scheme)
    reverse=torch.autograd.grad(value,c,load)[0]
    expected=evaluate(c,old);rv=torch.autograd.grad(expected,c,load)[0]
    torch.testing.assert_close(value,saved,atol=0,rtol=0)
    torch.testing.assert_close(value,expected,atol=TOL,rtol=TOL)
    torch.testing.assert_close(reverse,rv,atol=4*TOL,rtol=4*TOL)
    with torch.autograd.forward_ad.dual_level():
        primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(torch.autograd.forward_ad.make_dual(c,direction),scheme))
    torch.testing.assert_close(primal,value,atol=0,rtol=0)
    torch.testing.assert_close((reverse.double()*direction.double()).sum(),(load*tangent).sum(),atol=TOL,rtol=TOL)
    if DTYPE==torch.float64:
        with torch.no_grad():difference=(evaluate(c+2e-5*direction,old)-evaluate(c-2e-5*direction,old))/4e-5
        torch.testing.assert_close(tangent,difference,atol=3e-7,rtol=3e-6)
    value=evaluate(c,scheme)
    with torch.no_grad():scheme.boundaryProvider.bodies[-1].reps[0].edges.copy_(scheme.boundaryProvider.bodies[-1].reps[0].edges.flip(0))
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(value.sum(),c)


@pytest.mark.parametrize('scope',['concave','open','two_loops','wrong_winding','collinear','triangle','conditioned_triangle','live_shape','large_loop'])
def test_unqualified_surface_policy_keeps_complete_scene_stack(scope,monkeypatch):
    state,config,scheme=fixture(mixed=True);provider=scheme.boundaryProvider;body=provider.bodies[-1]
    if scope=='concave':body.reps=[SurfaceRep.polygon([[-.2,-.2],[.2,-.2],[0.,0.],[.2,.2],[-.2,.2]])]
    if scope=='open':body.reps[0].edges=body.reps[0].edges[:-1]
    if scope=='two_loops':body.reps=[SurfaceRep([[-.2,0.],[0.,-.2],[.2,0.],[0.,.2]],[[0,1],[1,0],[2,3],[3,2]],conditioned=False)]
    if scope=='wrong_winding':body.reps[0].background=1
    if scope=='collinear':body.reps=[SurfaceRep.polygon([[-.2,-.2],[0.,-.2],[.2,-.2],[.2,.2],[-.2,.2]])]
    if scope in ('triangle','conditioned_triangle'):body.reps=[SurfaceRep.polygon([[-.2,-.2],[.2,-.2],[0.,.2]],conditioned=scope=='conditioned_triangle')]
    if scope=='live_shape':body.reps[0].vertices.requires_grad_()
    if scope=='large_loop':body.reps=[SurfaceRep.regularPolygon((0.,0.),.1,65)]
    body.reps[0].to(DEVICE)
    from warpSPHBoundaries.native.polygon import PolygonEvaluator
    monkeypatch.setattr(PolygonEvaluator,'__init__',lambda *a,**k:pytest.fail('prepared part of an unqualified stack'))
    assert module.wallIntegrals(bind(state,scheme),state,config.kernel,.35) is None


@pytest.mark.parametrize('change',['vertices','edges','background','pose_storage'])
@requires_fp64
def test_collected_surface_guards_and_owned_status(change):
    state,config,scheme=fixture(mixed=True);provider=bind(state,scheme)
    with collectStepDecisions() as decisions:module.wallIntegrals(provider,state,config.kernel,.35)
    assert len(decisions)==2
    rep=provider.bodies[-1].reps[0]
    if change=='vertices':rep.vertices.add_(.001)
    if change=='edges':rep.edges=rep.edges.clone()
    if change=='background':rep.background=1
    if change=='pose_storage':scheme.rigidBodies[-1].orientation=scheme.rigidBodies[-1].orientation.clone()
    for d in decisions:
        with pytest.raises(RuntimeError,match='scope changed'):d.redo(d.values.cpu().tolist())


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA mixed precision surface component replay')
@requires_fp64
def test_surface_component_replay_input_status_and_recovery(capture_without_device_gc):
    state,config,scheme=fixture(mixed=True,vertices=8);provider=scheme.boundaryProvider
    def execute():return module.wallIntegrals(bind(state,scheme),state,config.kernel,.35)
    for _ in range(3):execute()
    graph=torch.cuda.CUDAGraph()
    with collectStepDecisions() as decisions,torch.cuda.graph(graph):captured=execute()
    assert len(decisions)==2
    h=state.supports.clone()
    for phase in range(3):
        state.positions.add_(.001);scheme.rigidBodies[-1].orientation.add_(.002);state.supports.copy_(h*.97)
        if phase==1:state.supports[0]=-1
        graph.replay()
        if phase==1:
            for d in decisions:
                with pytest.raises(ValueError,match='positive supports'):d.redo(d.values.cpu().tolist())
        else:
            for d in decisions:d.redo(d.values.cpu().tolist())
            expected=execute()
            for key in captured.out:torch.testing.assert_close(captured.out[key],expected.out[key],atol=0,rtol=0)


def surface_case():
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    def build(ctx):
        system=dambreakCase.buildSystem(ctx)
        target=ctx.schemeConfig.boundaryProvider.bodies[1]
        surface=target.reps[0].surface()
        target.reps=[SurfaceRep(surface.vertices,surface.edges,background=surface.background,conditioned=False,dtype=torch.float64).to(ctx.device)]
        return system
    return replace(dambreakCase,name='fluxbridge-mixed-fixed-surface',buildSystem=build)


@pytest.mark.parametrize('scheme_name',['deltaSPH','iisph','dfsph','dfsphPredictor','dfsphShift'])
@pytest.mark.parametrize('shifting',[None,False])
def test_surface_matched_simulation_and_complete_restart(tmp_path,scheme_name,monkeypatch,shifting):
    density.test_matched_short_simulation_and_restart(tmp_path,scheme_name,monkeypatch,shifting,two_boxes=True,
        case_override=surface_case(),expected_bodies=2,expect_modern=DTYPE==torch.float64)


@pytest.mark.parametrize('pressure',['hydrostatic','normal'])
@requires_fp64
def test_surface_actual_fixed_shape_trajectory_products(pressure,monkeypatch,tmp_path):
    from test_fluxbridgeMoments import test_actual_fixed_shape_trajectory_products
    test_actual_fixed_shape_trajectory_products(pressure,monkeypatch,tmp_path,two_boxes=True,surface_geometry=True)


@pytest.mark.parametrize('solid',['inside','outside'])
@requires_fp64
def test_edge_and_vertex_queries_preserve_surface_indicator_convention(solid):
    state,config,scheme=fixture(solid);provider=scheme.boundaryProvider
    rep=provider.bodies[0].reps[0];rb=scheme.rigidBodies[0]
    rb.centerOfMass=torch.zeros(2,device=DEVICE,dtype=torch.float64)
    rb.orientation=torch.zeros((),device=DEVICE,dtype=torch.float64)
    v=rep.vertices
    state.positions=torch.stack((v[0],v[1],(v[0]+v[1])/2,v.mean(0),v[2]))
    state.supports=torch.full((len(v)+1,),.35,device=DEVICE,dtype=torch.float64)
    provider=bind(state,scheme);old=density.legacy(scheme)
    expected=old.boundaryProvider.aggregate(state,.35,config.kernel,lean=True)
    actual=module.momentIntegrals(provider,state,config.kernel,.35)
    for key in actual.out:torch.testing.assert_close(actual.out[key],expected.out[key],atol=2e-9,rtol=2e-9)


@pytest.mark.skipif(DTYPE!=torch.float32,reason='retained mixed execution/topology precision policy')
@pytest.mark.parametrize('storage',[torch.float32,torch.float64])
def test_fp32_surface_policy_explicitly_retains_scene_without_execution_promotion(storage):
    state,config,scheme=fixture(mixed=True,storage=storage);provider=bind(state,scheme)
    assert provider.execution_dtype==torch.float32 and provider.compute_dtype(state)==torch.float64
    for evaluate in (module.densityIntegral,module.momentIntegrals,module.laplacianIntegral,module.wallIntegrals):
        assert evaluate(provider,state,config.kernel,.35) is None
    old=density.legacy(scheme)
    torch.testing.assert_close(density.density(state,config,scheme),density.density(state,config,old),atol=0,rtol=0)
    a=stack.wall(state,config,scheme);b=stack.wall(state,config,old)
    for key in a.agg.out:torch.testing.assert_close(a.agg.out[key],b.agg.out[key],atol=0,rtol=0)
    assert not hasattr(provider,'_fluxbridgeDensity')


@pytest.mark.skipif(DTYPE!=torch.float32,reason='retained mixed execution/topology precision policy')
def test_wider_box_queries_do_not_promote_process_edge_execution():
    state,config,scheme=stack.fixture();state.positions=state.positions.double()
    provider=bind(state,scheme)
    assert provider.execution_dtype==torch.float32 and provider.compute_dtype(state)==torch.float64
    assert module.momentIntegrals(provider,state,config.kernel,.35) is None
    assert module.wallIntegrals(provider,state,config.kernel,.35) is None
    torch.testing.assert_close(density.density(state,config,scheme),density.density(state,config,density.legacy(scheme)),atol=0,rtol=0)
