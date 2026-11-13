"""Explicit retained-profile needs; tiny repeated controls omit video."""
from types import SimpleNamespace as NS
import pytest
import torch
import test_fluxbridgeDensity as density
import test_fluxbridgeViscosity as viscosity
from warpSPH.configurations.moduleConfigurations.shifting import ShiftingScheme
from warpSPH.modules.analyticBoundary import stages
from warpSPH.modules.analyticBoundary.wallTerms import evaluateWall
from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
from warpSPH.utils.stepDecisions import collectStepDecisions
pytestmark=density.pytestmark
DTYPE,DEVICE,TOL=density.DTYPE,density.DEVICE,density.TOL


@pytest.mark.parametrize('active,iterations,kind,needs',[
    (False,1,ShiftingScheme.deltaSPH,False),(True,0,ShiftingScheme.deltaSPH,False),
    (True,1,ShiftingScheme.none,False),(True,1,ShiftingScheme.deltaSPH,True)])
def test_stage_prepares_only_consumed_profiles_and_preserves_geometry(active,iterations,kind,needs,monkeypatch):
    state,config,scheme=viscosity.fixture();old=density.legacy(scheme);provider=scheme.boundaryProvider
    gravity=state.positions.new_tensor([.3,-2.])
    expected=evaluateWall(old.boundaryProvider,state,config,old,gravity)
    scheme.shiftProperties=NS(active=active,iterations=iterations,scheme=kind)
    monkeypatch.setattr(stages,'computeGravity',lambda *a,**k:gravity)
    from warpSPHBoundaries.native import edge
    plan=edge._plan;calls=[]
    def selected(kernel,*a,**k):
        assert needs and kernel.endswith('p5'),'unconsumed coefficient plan was prepared'
        return plan(kernel,*a,**k)
    profiles=provider.profiles
    def request(*a,**k):calls.append(k['profiles']);return profiles(*a,**k)
    monkeypatch.setattr(edge,'_plan',selected);monkeypatch.setattr(provider,'profiles',request)
    actual=stages.evaluateStageWall(state,config,scheme,None)
    assert calls==[('tens',) if needs else ()]
    assert ('tens' in actual.agg.out)==needs
    for key in ('lam','G','Cov','cover'):
        torch.testing.assert_close(actual.agg.out[key],expected.agg.out[key],atol=TOL,rtol=TOL)
    axes=state.positions.new_tensor([.3,.7]).expand_as(state.positions)
    torch.testing.assert_close(actual.agg.cone_area(axes,.7),expected.agg.cone_area(axes,.7),atol=0,rtol=0)
    torch.testing.assert_close(actual.agg.dir_extreme(state.velocities[None]),expected.agg.dir_extreme(state.velocities[None]),atol=0,rtol=0)
    torch.testing.assert_close(computeWallViscosity(state,config,scheme,actual),computeWallViscosity(state,config,old,expected),atol=TOL,rtol=TOL)


def test_profile_cache_reuses_superset_and_upgrades_missing_requests():
    state,config,scheme=viscosity.fixture();provider=scheme.boundaryProvider
    gravity=state.positions.new_tensor([.3,-2.])
    def evaluate(profiles):return evaluateWall(provider,state,config,scheme,gravity,profiles=profiles)
    small=evaluate(())
    assert 'tens' not in small.agg.out and evaluate(()) is small
    full=evaluate(('tens',))
    assert full is not small and 'tens' in full.agg.out
    assert evaluate(()) is full and evaluate(('tens',)) is full
    snapshot=small.G.clone();state.positions.add_(.001)
    changed=evaluate(())
    assert changed is not full and 'tens' not in changed.agg.out
    torch.testing.assert_close(small.G,snapshot,atol=0,rtol=0)
    with pytest.raises(ValueError,match='profiles'):evaluate(('cover',))


def test_friction_does_not_prepare_tensile_without_a_passed_wall(monkeypatch):
    from warpSPH.modules.xsph.xsph import computeBoundaryFriction
    from warpSPH.modules import gravity as gravity_module
    state,config,scheme=viscosity.fixture();old=density.legacy(scheme)
    gravity=state.positions.new_tensor([.3,-2.])
    reference=evaluateWall(old.boundaryProvider,state,config,old,gravity)
    expected=computeBoundaryFriction(state,config,old,None,coefficient=.2,wall=reference)
    monkeypatch.setattr(gravity_module,'computeGravity',lambda *a,**k:gravity)
    from warpSPHBoundaries.native import edge
    def forbidden(*a,**k):raise AssertionError('friction prepared an unused coefficient plan')
    monkeypatch.setattr(edge,'_plan',forbidden)
    actual=computeBoundaryFriction(state,config,scheme,None,coefficient=.2)
    torch.testing.assert_close(actual,expected,atol=TOL,rtol=TOL)
    assert 'tens' not in scheme.boundaryProvider._wallCache[2].agg.out


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA geometry-only component replay')
def test_geometry_only_wall_and_viscosity_replay(capture_without_device_gc):
    state,config,scheme=viscosity.fixture();provider=scheme.boundaryProvider
    gravity=state.positions.new_tensor([.3,-2.])
    def execute():
        packet=evaluateWall(provider,state,config,scheme,gravity,profiles=())
        return packet,computeWallViscosity(state,config,scheme,packet)
    for _ in range(3):execute()
    graph=torch.cuda.CUDAGraph()
    with collectStepDecisions() as decisions:
        with torch.cuda.graph(graph):packet,captured=execute()
    assert len(decisions)==2
    assert 'tens' not in packet.agg.out
    for phase in (0,1,2):
        state.positions.add_(.001);state.supports.mul_(.99)
        if phase==1:state.supports[0]=-1
        if phase==2:state.supports[0]=.35
        graph.replay()
        if phase==1:
            with pytest.raises(ValueError,match='positive supports'):
                decisions[0].redo(decisions[0].values.cpu().reshape(-1).tolist())
        else:
            for d in decisions:d.redo(d.values.cpu().reshape(-1).tolist())
            expected,velocity=execute()
            for key in packet.agg.out:torch.testing.assert_close(packet.agg.out[key],expected.agg.out[key],atol=0,rtol=0)
            torch.testing.assert_close(captured,velocity,atol=0,rtol=0)
