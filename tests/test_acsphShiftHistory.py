"""Actual finalize/roll and variable-step BDF invariants for Q4 mesh frames."""
from types import SimpleNamespace as NS
import pytest
import torch
from warpSPHCore import get_torch_precision
from warpSPH.systems.artificialCompressible import ArtificialCompressibleSystem, bdfCoefficients
from warpSPH.modules.artificialCompressible.referenceExecution.shift_history import relabel_position_history, validate_history_restart


@pytest.mark.parametrize('varying_dt',[False,True])
@pytest.mark.parametrize('speed,acceleration',[(0.,0.),(.2,0.),(.2,.3)])
def test_variable_step_bdf_removes_arbitrary_mesh_displacements(varying_dt,speed,acceleration):
    # Polynomial physical motion is exact under BDF2. Mesh shifts vary in sign
    # and size independently of dt; every stored sample must use the same frame.
    dtype=torch.float64
    previous_dt=.01;t=0.;mesh=0.
    physical=lambda z:speed*z+.5*acceleration*z*z
    system=NS(positionsPrev=torch.tensor([[physical(t),0.]],dtype=dtype),positionsPrev2=torch.tensor([[physical(-previous_dt),0.]],dtype=dtype))
    for n in range(1,41):
        dt=.01*(1.+.1*((n%3)-1)) if varying_dt else .01
        alpha,beta,gamma,_=bdfCoefficients(dt,previous_dt)
        velocity=speed+acceleration*(t+dt)
        pre=(velocity-beta*system.positionsPrev-gamma*system.positionsPrev2)/alpha
        # y components have zero physical velocity.
        pre[:,1]=( -beta*system.positionsPrev[:,1]-gamma*system.positionsPrev2[:,1])/alpha
        torch.testing.assert_close(pre[0,0],torch.tensor(physical(t+dt)+mesh,dtype=dtype),rtol=1e-11,atol=1e-12)
        shift=torch.tensor([[(-1.)**n*.003*(n%4),0.]],dtype=dtype)
        post=pre+shift
        relabel_position_history(system,shift)
        system.positionsPrev2=system.positionsPrev;system.positionsPrev=post
        t+=dt;previous_dt=dt;mesh+=float(shift[0,0])


def test_real_finalize_relabels_actual_collision_shift_before_history_roll(monkeypatch):
    from test_acsphReferenceSolver import fixture
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.modules.artificialCompressible import dyngpusphReference as ref
    from warpSPH.modules.artificialCompressible.dualTime import DualTimeResult,exactDeltaUpdate
    state,config,adjacency=fixture([[0.,.00075],[-.00075,0.],[1.6095,0.]],[0,1,1])
    scheme=ArtificialCompressibleSPHConfig();scheme.acParams.referenceModel='dyngpusph-static-2d';scheme.shiftProperties.active=True
    scheme._dyngpusphExecution=NS(shift_history='relabel')
    system=ArtificialCompressibleSystem(state=state,domain=config.domain,adjacency=adjacency)
    before=state.positions.clone();system.positionsPrev=before.clone();system.positionsPrev2=before.clone()
    applied=torch.zeros_like(before);applied[0,0]=.0001
    # Emulate the wall-only branch: actual shift is nonzero even when the source
    # recorded shift/history mask is zero. Finalize must use the applied value.
    monkeypatch.setattr(ref,'external_shift',lambda *args:applied)
    result=DualTimeResult(before.clone(),state.velocities,state.pressures,1,-9.)
    update=exactDeltaUpdate(result,state,1e-4,2)
    system.finalize(system,1e-4,[(adjacency,state)],[update],[1.],config=config,schemeConfig=scheme)
    assert torch.equal(system.state.positions,before+applied)
    assert torch.equal(system.positionsPrev2,before+applied)
    assert torch.equal(system.positionsPrev,system.state.positions)
    assert torch.equal(system.state.positions[1:],before[1:])


def test_history_frame_switch_is_rejected_at_late_restart():
    validate_history_restart('relabel','source',0)
    validate_history_restart('relabel','relabel',30)
    validate_history_restart('source','source',30)
    with pytest.raises(ValueError,match='original IC'):
        validate_history_restart('relabel','source',30)
    with pytest.raises(ValueError,match='original IC'):
        validate_history_restart('source','relabel',30)
