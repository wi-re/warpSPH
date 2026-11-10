"""Complete restart guards and separate field-remap ablations."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from acsph_reference.fluid_matrix import validate_restart


def saved_pair():
    row=dict(case='hydrostaticColumn',scheme='artificialCompressible',boundary='particles',precision='float32',params={},scheme_settings={},acsph_variant=dict(position_form='incremental'),qualification_stop_policy=dict(startupSteps=30),spec=dict(nx=128,tLimit=4.),acsph_diagnostic=dict(trace_phases=True))
    names=('adjacency','domain','t','positionsPrev','positionsPrev2','velocitiesPrev','velocitiesPrev2','dtPrev','positionLow','positionStep')
    system={k:torch.zeros(2,dtype=torch.float32) for k in names}
    system['state']=NS(positions=torch.zeros((2,2),dtype=torch.float32))
    saved=dict(schema='reference-motion-1',step=500,matrixRow=deepcopy(row),system=system,clock=dict(policy='adaptive',nextDt=.00625))
    row['spec']['resumeStepOffset']=500
    return saved,row


def test_restart_allows_observers_but_rejects_frame_model_precision_or_missing_history():
    saved,row=saved_pair();row['acsph_diagnostic']['capture_steps']=[501]
    validate_restart(saved,row,torch.float32)
    for name,value in [('acsph_variant',dict(position_form='absolute')),('precision','float64'),('case','sloshingTank'),('acsph_neighbor_backend','native'),('acsph_wrap','compensated'),('acsph_initial_fields',dict(path='initial.npz',sha256='declared'))]:
        altered=deepcopy(row);altered[name]=value
        with pytest.raises(ValueError,match='Restart changes'):validate_restart(saved,altered,torch.float32)
    with pytest.raises(ValueError,match='precision differs'):validate_restart(saved,row,torch.float64)
    saved['system']['positionLow']=None
    with pytest.raises(ValueError,match='low coordinate'):validate_restart(saved,row,torch.float32)


def test_restart_rejects_clock_and_offset_or_shift_switch():
    saved,row=saved_pair();row['spec']['resumeStepOffset']=499
    with pytest.raises(ValueError,match='offset'):validate_restart(saved,row,torch.float32)
    row['spec']['resumeStepOffset']=500;row['acsph_diagnostic']['shift_active']=False
    with pytest.raises(ValueError,match='physical diagnostic'):validate_restart(saved,row,torch.float32)
    del row['acsph_diagnostic']['shift_active'];saved['clock']['nextDt']=0
    with pytest.raises(ValueError,match='nonterminal'):validate_restart(saved,row,torch.float32)


@pytest.mark.parametrize('velocity,pressure',[(True,True),(False,True),(True,False)])
def test_field_remap_ablation_preserves_displacement_and_shift_history(monkeypatch,velocity,pressure):
    from warpSPH.modules.artificialCompressible import dyngpusphReference as ref,dyngpusphShifting as shifting
    state=NS(kinds=torch.zeros(2,dtype=torch.int32),velocities=torch.zeros((2,2)),pressures=torch.zeros(2))
    shift=torch.full((2,2),.01);recorded=shift.clone();new_v=torch.ones((2,2));new_p=torch.ones(2)
    monkeypatch.setattr(shifting,'shift_and_remap',lambda *a,**kw:(shift,recorded,new_p,new_v,torch.ones(2)))
    sc=NS(_dyngpusphExecution=NS(shift_count='single',remap_count='single',cell_membership='live',remap_velocity=velocity,remap_pressure=pressure),_dyngpusphShiftPairMultiplicity=3,_dyngpusphSurface=(None,None,None),_dyngpusphBDFAlpha=2.)
    result=ref.external_shift(state,NS(),sc,.1)
    assert result is shift and torch.equal(sc._dyngpusphShift,recorded)
    assert torch.equal(sc._dyngpusphShiftBDF,2*recorded)
    assert torch.equal(state.velocities,new_v if velocity else torch.zeros_like(new_v))
    assert torch.equal(state.pressures,new_p if pressure else torch.zeros_like(new_p))


def test_restart_restores_first_rhs_forcing_and_case_phase():
    from acsph_reference.fluid_matrix import restore_forcing
    from warpSPH.configurations.moduleConfigurations.gravity import GravityType
    direction=torch.tensor([0.,-1.])
    gravity=NS(active=True,type=GravityType.Directional,magnitude=9.81,direction=direction,origin=torch.zeros(2))
    ctx=NS(schemeConfig=NS(gravityConfig=gravity),config=NS(device='cpu',dtype=torch.float32),scratch={})
    saved=dict(matrixRow=dict(case='sloshingTank'),resolvedScheme=dict(gravityConfig=dict(active=True,type='Directional',magnitude=9.81,direction=[-.05600576475262642,-.9984304308891296],origin=[0.,0.])),caseScratch=dict(rollAngle=.056035083))
    restore_forcing(ctx,saved)
    assert gravity.direction is direction
    assert torch.equal(gravity.direction,torch.tensor(saved['resolvedScheme']['gravityConfig']['direction']))
    assert ctx.scratch['rollAngle']==saved['caseScratch']['rollAngle']
    assert gravity.direction[0]*gravity.magnitude != 0


def test_restart_rejects_missing_forcing_state():
    from acsph_reference.fluid_matrix import restore_forcing
    with pytest.raises(ValueError,match='gravity configuration'):
        restore_forcing(NS(),dict(resolvedScheme={}))


def test_complete_restart_allows_a_short_observation_prefix_only():
    saved,row=saved_pair();row['spec']['nSteps']=10
    validate_restart(saved,row,torch.float32)
    row['spec']['tLimit']=2.
    with pytest.raises(ValueError,match='case specification'):
        validate_restart(saved,row,torch.float32)


def test_legacy_adjacency_defaults_restore_without_inventing_particle_state():
    from warpSPHCore import AdjacencyList
    from acsph_reference.diagnostic_state import map_tensors, tensor_fingerprints
    adjacency = AdjacencyList(None, torch.tensor([0],dtype=torch.int32),
        torch.tensor([1],dtype=torch.int32),torch.tensor([0],dtype=torch.int32),1,1)
    before = tensor_fingerprints(adjacency)
    del adjacency.searchBackend
    del adjacency.searchContext
    restored = map_tensors(adjacency,device='cpu')
    assert restored.searchBackend == 'warp' and restored.searchContext is None
    assert tensor_fingerprints(adjacency) == tensor_fingerprints(restored) == before
    del adjacency.paddedJ
    with pytest.raises(ValueError,match='required field AdjacencyList.paddedJ'):
        map_tensors(adjacency,device='cpu')
