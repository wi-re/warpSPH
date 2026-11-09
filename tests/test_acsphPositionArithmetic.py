"""Position-only FP32 arithmetic: BDF invariance and sub-ULP shift bookkeeping."""
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from warpSPH.modules.artificialCompressible.referenceExecution import arithmetic,ExecutionOptions
from warpSPH.modules.artificialCompressible.referenceExecution.qualified_reference import QualifiedReference
from warpSPH.systems.artificialCompressible import bdfCoefficients


def test_difference_position_bdf_is_translation_invariant_at_rest(tmp_path):
    x=torch.full((4,2),.6);v=torch.full_like(x,.002)
    p=SimpleNamespace(history=(x,x,v,v),bdf=bdfCoefficients(.00625,.00625)[:3],positionOrigin=None)
    q=QualifiedReference(tmp_path,position_bdf='differences')
    dx,dv=q.source_bdf(p,x,v)
    assert torch.count_nonzero(dx)==0
    source=QualifiedReference(tmp_path/'source').source_bdf(p,x,v)
    assert torch.equal(dv,source[1]),'Position-only control changed velocity BDF'


@pytest.mark.parametrize('dt,previous',[(1e-5,1.2e-5),(.00625,.00625)])
def test_increment_position_bdf_resolves_small_constant_velocity(tmp_path,dt,previous):
    x=torch.full((4,2),.6);v=torch.full_like(x,.001)
    p=SimpleNamespace(history=(x,x,v,v),bdf=bdfCoefficients(dt,previous)[:3],positionOrigin=x,previousPositionStep=v*previous)
    dx,dv=QualifiedReference(tmp_path,position_form='incremental').source_bdf(p,v*dt,v)
    torch.testing.assert_close(dx,v,rtol=4e-7,atol=1e-12)
    source=arithmetic.launch(arithmetic._bdf,[v,v,v,*p.bdf],torch.empty_like(v))
    assert torch.equal(dv,source)


def test_combined_position_addition_retains_sum_of_sub_ulp_increments():
    x=torch.ones((4,2));ulp=torch.nextafter(x,torch.full_like(x,float('inf')))-x
    slope=.3*ulp
    sequential=x
    for _ in range(3):sequential=arithmetic.rk(sequential,slope,1.)
    combined=arithmetic.rk_three(x,[slope]*3,[1.]*3)
    assert torch.equal(sequential,x)
    assert torch.equal(combined,x+ulp)


@pytest.mark.parametrize('frame',['source','relabel'])
def test_reference_compensated_shift_keeps_physical_increment_in_relabel_frame(monkeypatch,frame):
    from test_acsphReferenceSolver import fixture
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.modules.artificialCompressible import dyngpusphReference as ref
    from warpSPH.modules.artificialCompressible.dualTime import DualTimeResult,exactDeltaUpdate
    from warpSPH.systems.artificialCompressible import ArtificialCompressibleSystem
    state,config,adj=fixture([[.6,.3],[0.,0.]],[0,1]);scheme=ArtificialCompressibleSPHConfig()
    scheme.acParams.referenceModel='dyngpusph-static-2d';scheme.acParams.incrementalPositions=True;scheme.acParams.bdfShiftCorrection=False
    scheme.shiftProperties.active=True;scheme._dyngpusphExecution=SimpleNamespace(shift_history=frame)
    system=ArtificialCompressibleSystem(state=state,domain=config.domain,adjacency=adj)
    old=state.positions.clone();system.positionsPrev=old.clone();system.positionsPrev2=old.clone()
    step=torch.zeros_like(old);step[0,0]=1e-9
    target=old+step;low=(old-target)+step
    shift=torch.zeros_like(old);shift[0,0]=1e-4
    monkeypatch.setattr(ref,'external_shift',lambda *args:shift)
    result=DualTimeResult(target,state.velocities,state.pressures,1,-9.,step,low)
    update=exactDeltaUpdate(result,state,.001,2)
    system.finalize(system,.001,[(adj,state)],[update],[1.],config=config,schemeConfig=scheme)
    torch.testing.assert_close(system.state.positions.double()+system.positionLow.double(),old.double()+step.double()+shift.double(),rtol=0,atol=1e-11)
    expected=step if frame=='relabel' else step+shift
    assert torch.equal(system.positionStep,expected)


def test_position_policy_rejects_ambiguous_increment_bdf():
    with pytest.raises(ValueError,match='already use'):
        ExecutionOptions(Path('/tmp'),position_form='incremental',position_bdf='differences')
