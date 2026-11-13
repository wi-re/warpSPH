"""Shared wall-stage profile selection, units and first-order lifetimes.

Tiny repeated trajectory controls in the shared matrix deliberately omit video.
"""
import pytest
import torch
import test_fluxbridgeDensity as density
import test_fluxbridgeViscosity as viscosity
from warpSPHBoundaries.scene import WallOutput
from warpSPH.modules.analyticBoundary import fluxbridgeDensity as module
from warpSPH.modules.analyticBoundary.wallTerms import evaluateWall
from warpSPH.utils.stepDecisions import collectStepDecisions
pytestmark=density.pytestmark
DTYPE,DEVICE,TOL=density.DTYPE,density.DEVICE,density.TOL


def wall(state,config,scheme):
    return evaluateWall(scheme.boundaryProvider,state,config,scheme,state.positions.new_tensor([.3,-2.]))


@pytest.mark.parametrize('kernel',[density.KernelFunctions.Wendland2,density.KernelFunctions.Wendland4])
@pytest.mark.parametrize('solid',['inside','outside'])
def test_owned_full_packet_units_queries_and_retired_plan_requests(kernel,solid,monkeypatch):
    state,config,scheme=viscosity.fixture(kernel=kernel)
    scheme.boundaryProvider.bodies[0].reps[0].solid=solid
    state.supports=state.supports*state.supports.new_tensor([.8,.9,1.,.7,.6])
    old=density.legacy(scheme);expected=wall(state,config,old)
    outputs=(WallOutput('m1',0,'m1'),WallOutput('a',0,'a1g1'),WallOutput('c',0,'cov'),WallOutput('g',0,'g0'),WallOutput('l',0,'lam'))
    field=state.positions.new_tensor([.2,-.7]).expand(1,len(state.positions),2)
    expected_moments=expected.agg.evaluate(outputs,a1=field)
    provider=scheme.boundaryProvider
    from warpSPHBoundaries.native import edge
    plan=edge._plan;requested=[]
    profiles=provider.profiles;profile_requests=[]
    def named_profiles(*a,**k):
        profile_requests.append(k['profiles'])
        return profiles(*a,**k)
    monkeypatch.setattr(provider,'profiles',named_profiles)
    def traced(kernel,*a,**k):
        requested.append(kernel)
        assert kernel.endswith('p5'),'selected wall prepared an old W/cone/Laplacian plan'
        return plan(kernel,*a,**k)
    def forbidden(*a,**k):raise AssertionError('selected wall requested the old full aggregate')
    monkeypatch.setattr(edge,'_plan',traced);monkeypatch.setattr(provider,'aggregate',forbidden)
    actual=wall(state,config,scheme)
    assert profile_requests==[('tens',)]
    assert all(k.endswith('p5') for k in requested)  # A warm fused cache need not prepare again.
    workspace=provider._fluxbridgeDensity.step
    assert workspace.evaluator.bundle=='wcsph_extended' and workspace.evaluator.cover_mode=='gradient'
    for key in ('lam','G','Cov','cover','tens'):
        torch.testing.assert_close(actual.agg.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    for key,value in actual.agg.evaluate(outputs,a1=field).items():
        torch.testing.assert_close(value,expected_moments[key],atol=TOL,rtol=TOL)
    axes=state.positions.new_tensor([.3,.7]).expand_as(state.positions)
    vectors=state.velocities[None]
    torch.testing.assert_close(actual.agg.cone_area(axes,.7),expected.agg.cone_area(axes,.7),atol=0,rtol=0)
    torch.testing.assert_close(actual.agg.dir_extreme(vectors),expected.agg.dir_extreme(vectors),atol=0,rtol=0)
    # Smaller W/Laplacian requests must not replace the extended workspace.
    snapshot={k:v.clone() for k,v in actual.agg.out.items()}
    density.density(state,config,scheme)
    module.laplacianIntegral(provider,state,config.kernel,.35)
    assert provider._fluxbridgeDensity.step is workspace
    for key in actual.agg.out:torch.testing.assert_close(actual.agg.out[key],snapshot[key],atol=0,rtol=0)
    with pytest.raises(NotImplementedError,match='scheme-W'):
        actual.agg.evaluate((WallOutput('bad',1,'m1'),))
    with pytest.raises(NotImplementedError,match='Unported'):
        actual.agg.evaluate((WallOutput('bad',0,'unknown'),))


@pytest.mark.parametrize('profiles',[(),('cover',),('tens',),('cover','tens'),('tens','cover')])
def test_explicit_profile_bridge_selects_only_named_groups(profiles):
    state,config,scheme=viscosity.fixture();provider=scheme.boundaryProvider
    expected=wall(state,config,density.legacy(scheme))
    from warpSPH.boundary import bindBodies
    bindBodies(provider,scheme.rigidBodies,dtype=provider.compute_dtype(state))
    selected=provider.profiles(state,.35,config.kernel,profiles=profiles)
    assert set(selected.out)==set(profiles)
    assert tuple(g.kernel for g in selected.groups)==tuple('cone' if p=='cover' else 'w2p5' for p in profiles)
    for p in profiles:torch.testing.assert_close(selected.out[p],expected.agg.out[p],atol=0,rtol=0)
    for bad in (('cover','cover'),('w',),('lap',)):
        with pytest.raises(ValueError,match='profiles'):provider.profiles(state,.35,config.kernel,profiles=bad)
    with pytest.raises(NotImplementedError,match='fixed adjacency'):
        provider.profiles(state,.35,config.kernel,profiles=profiles,fixedAdjacency=False)


@pytest.mark.parametrize('solid',['inside','outside'])
def test_cover_first_moment_pose_support_products_and_interleaved_lifetimes(solid):
    state,config,scheme=viscosity.fixture();scheme.boundaryProvider.bodies[0].reps[0].solid=solid
    old=density.legacy(scheme);rb=scheme.rigidBodies[0]
    x,h=state.positions.clone(),state.supports.clone();center,angle=rb.centerOfMass.clone(),rb.orientation.clone()
    pattern=torch.sin(torch.arange(len(h),device=DEVICE,dtype=DTYPE)+.3)
    direction=x.new_tensor([.03,-.02,.01,.02,-.01,.03])
    def evaluate(c,sc):
        state.positions=x+c[:2];state.supports=h*(1+c[2]*pattern)
        rb.centerOfMass=center+c[3:5];rb.orientation=angle+c[5]
        value=wall(state,config,sc)
        first=value.agg.evaluate((WallOutput('m',0,'m1'),))['m']
        return torch.cat((first.flatten(),value.agg.out['cover'].flatten()))
    control=x.new_zeros(6,requires_grad=True)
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


def test_snapshot_versions_budget_failure_ownership_and_retained_scope(monkeypatch):
    state,config,scheme=viscosity.fixture();state.positions.requires_grad_();original=state.positions
    packet=wall(state,config,scheme)
    with torch.no_grad():scheme.boundaryProvider.bodies[0].reps[0].hi.add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):
        torch.autograd.grad(packet.agg.out['cover'].sum(),original)
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',1)
        with pytest.raises(ValueError,match='budget'):wall(state,config,scheme)
    state.positions=state.positions.detach();state.supports[0]=-1
    with collectStepDecisions() as decisions:
        # Isolate the public canonical snapshot; the invalid status must be
        # consumed before any retained profile/contact request is accepted.
        from warpSPH.boundary import bindBodies
        bindBodies(scheme.boundaryProvider,scheme.rigidBodies,dtype=DTYPE)
        module.wallIntegrals(scheme.boundaryProvider,state,config.kernel,.35)
        state.supports[0]=.35
        module.wallIntegrals(scheme.boundaryProvider,state,config.kernel,.35)
    with pytest.raises(ValueError,match='positive supports'):decisions[0].redo(decisions[0].values.cpu().reshape(-1).tolist())
    assert decisions[1].redo(decisions[1].values.cpu().reshape(-1).tolist()) is False
    scheme.rigidBodies[0].dynamic=True
    class ReachedScene(Exception):pass
    monkeypatch.setattr(scheme.boundaryProvider,'aggregate',lambda *a,**k:(_ for _ in ()).throw(ReachedScene()))
    with pytest.raises(ReachedScene):wall(state,config,scheme)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA component replay')
def test_extended_component_replay_pose_queries_support_status_and_recovery(capture_without_device_gc):
    state,config,scheme=viscosity.fixture();provider=scheme.boundaryProvider
    from warpSPH.boundary import bindBodies
    def execute():
        bindBodies(provider,scheme.rigidBodies,dtype=DTYPE)
        return module.wallIntegrals(provider,state,config.kernel,.35)
    for _ in range(3):execute()
    graph=torch.cuda.CUDAGraph()
    with collectStepDecisions() as decisions:
        with torch.cuda.graph(graph):captured=execute()
    assert len(decisions)==1
    def check():
        for d in decisions:d.redo(d.values.cpu().reshape(-1).tolist())
    for phase in (0,1,2):
        state.positions.add_(.001);state.supports.mul_(.99);scheme.rigidBodies[0].orientation.add_(.001)
        if phase==1:state.supports[0]=-1
        if phase==2:state.supports[0]=.35
        graph.replay()
        if phase==1:
            with pytest.raises(ValueError,match='positive supports'):check()
        else:
            check();expected=execute()
            for key in captured.out:torch.testing.assert_close(captured.out[key],expected.out[key],atol=0,rtol=0)


def test_query_kind_mask_is_preserved_across_every_shared_contract():
    state,config,scheme=viscosity.fixture();provider=scheme.boundaryProvider;old=density.legacy(scheme)
    state.positions=state.positions.new_tensor([[.4,.08],[.4,.08],[.4,.08],[.8,.8],[.8,.8]],requires_grad=True)
    state.kinds=state.kinds.new_tensor([0,1,2,0,1])
    allowed=state.kinds==0
    torch.testing.assert_close(density.density(state,config,scheme),density.density(state,config,old),atol=TOL,rtol=TOL)
    from warpSPH.boundary import bindBodies
    bindBodies(provider,scheme.rigidBodies,dtype=provider.compute_dtype(state))
    modern_moments=module.momentIntegrals(provider,state,config.kernel,.35)
    old_moments=old.boundaryProvider.aggregate(state,.35,config.kernel,lean=True)
    for key in modern_moments.out:
        torch.testing.assert_close(modern_moments.out[key],old_moments.out[key],atol=TOL,rtol=TOL)
    packet=module.laplacianIntegral(provider,state,config.kernel,.35)
    assert not packet.out['lap'][:,~allowed].any() and not packet._fluxbridgeLaplacianActivity[:,~allowed].any()
    actual=wall(state,config,scheme);expected=wall(state,config,old)
    assert actual.agg.out['lam'][0,3]==1 and actual.agg.out['lam'][0,4]==0
    for key in ('lam','G','Cov','cover','tens'):
        torch.testing.assert_close(actual.agg.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    first=actual.agg.evaluate((WallOutput('m',0,'m1'),))['m']
    expected_first=expected.agg.evaluate((WallOutput('m',0,'m1'),))['m']
    torch.testing.assert_close(first,expected_first,atol=TOL,rtol=TOL)
    value=actual.agg.out['G'].sum()+actual.agg.out['cover'].sum()+first.sum()+packet.out['lap'].sum()
    derivative=torch.autograd.grad(value,state.positions)[0]
    assert not derivative[~allowed].any()
    workspace=provider._fluxbridgeDensity.step
    state.kinds[0]=1
    assert density.density(state,config,scheme)[0]==0
    assert provider._fluxbridgeDensity.step is workspace
    with pytest.raises(ValueError,match='a1'):
        actual.agg.evaluate((WallOutput('bad',0,'a1g1'),))



def test_wall_cache_tracks_query_kinds_and_solid_policy():
    state,config,scheme=viscosity.fixture();old=density.legacy(scheme)
    gravity=state.positions.new_tensor([.3,-2.])
    def execute(sc):return evaluateWall(sc.boundaryProvider,state,config,sc,gravity)
    first=execute(scheme);snapshot=first.agg.out['lam'].clone()
    assert execute(scheme) is first
    state.kinds[0]=1
    changed=execute(scheme)
    assert changed is not first and changed.agg.out['lam'][0,0]==0
    state.kinds[0]=0
    restored=execute(scheme)
    torch.testing.assert_close(restored.agg.out['lam'],snapshot,atol=0,rtol=0)
    rep=scheme.boundaryProvider.bodies[0].reps[0];rep.solid='inside'
    flipped=execute(scheme);expected=execute(old)
    assert flipped is not restored
    for key in ('lam','G','Cov','cover','tens'):
        torch.testing.assert_close(flipped.agg.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    torch.testing.assert_close(first.agg.out['lam'],snapshot,atol=0,rtol=0)
