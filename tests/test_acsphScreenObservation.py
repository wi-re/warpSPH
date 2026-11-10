"""Observational paired flags preserve the first state without disabling guards."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from scripts.acsph_reference import fluid_matrix


def fixture(tmp_path, monkeypatch, observe=True):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    control=tmp_path/'control.jsonl'
    control.write_text(json.dumps(dict(t=0.,maxVelocity=1.,pseudoIterations=10))+'\n'+
                       json.dumps(dict(t=1.,maxVelocity=1.,pseudoIterations=10))+'\n')
    scheme=SimpleNamespace(_dyngpusphShift=True,
        _dyngpusphExecution=SimpleNamespace(trace_phases=False),
        _dyngpusphSolveDiagnostics=dict(iterations=200,exitReason='iteration-cap',
            epsilonV=-4.,epsilonP=-5.,checkedV=-4.,checkedP=-5.))
    ctx=SimpleNamespace(config=SimpleNamespace(domain=SimpleNamespace(periodic=torch.tensor([False,False]))),
        schemeConfig=scheme,scratch=dict(acsphMatrixInitialKE=100.))
    state=SimpleNamespace(kinds=torch.tensor([0]),masses=torch.ones(1),velocities=torch.tensor([[2.,0.]]))
    system=SimpleNamespace(state=state,t=.31,dtPrev=.01)
    row=dict(boundary='particles',qualification_stop_policy=dict(startupSteps=30,consecutivePostStartupCaps=50),
        acsph_peak_control=str(control),acsph_screen_iterations=True,acsph_screen_observe_only=observe)
    saved=[]
    monkeypatch.setattr(fluid_matrix,'checkpoint',lambda c,s,step,r,out:saved.append((step,c.scratch['acsphMatrixConsecutiveCaps'])))
    return ctx,system,row,saved


def test_observation_saves_first_flag_with_current_guard_counter(tmp_path,monkeypatch):
    ctx,system,row,saved=fixture(tmp_path,monkeypatch)
    fluid_matrix.accepted(ctx,system,31,row,tmp_path)
    assert saved==[(31,1)]
    flag=json.loads((tmp_path/'first-paired-flag.json').read_text())
    assert flag['step']==31 and 'paired peak speed' in flag['flags']
    assert not (tmp_path/'first-numerical-failure.json').exists()
    system.t=.32
    fluid_matrix.accepted(ctx,system,32,row,tmp_path)
    assert saved==[(31,1)]
    assert ctx.scratch['acsphMatrixConsecutiveCaps']==2
    ctx.scratch['acsphMatrixConsecutiveCaps']=49
    with pytest.raises(RuntimeError,match='sustained post-startup'):
        fluid_matrix.accepted(ctx,system,80,row,tmp_path)
    assert saved[-1]==(80,50)
    assert json.loads((tmp_path/'first-numerical-failure.json').read_text())['stopStep']==80


def test_default_screen_still_stops(tmp_path,monkeypatch):
    ctx,system,row,saved=fixture(tmp_path,monkeypatch,observe=False)
    with pytest.raises(RuntimeError,match='paired numerical screening flag'):
        fluid_matrix.accepted(ctx,system,31,row,tmp_path)
    assert saved==[(31,1)]
    assert (tmp_path/'first-numerical-failure.json').exists()


def test_record_only_screen_retains_first_flags_before_the_caller_filters_them(tmp_path):
    from scripts.acsph_reference.qualification_screen import record_first_observation
    calls=[];detail=dict(flags=['paired peak speed'],candidatePeak=2.)
    assert record_first_observation(tmp_path,31,.31,detail,lambda:calls.append('state saved'))
    detail['flags'].clear()  # The continue policy must not erase the receipt.
    flag=json.loads((tmp_path/'first-screen-observation.json').read_text())
    assert flag['pairing']['flags']==['paired peak speed'] and calls==['state saved']
    assert not record_first_observation(tmp_path,32,.32,dict(flags=['iteration increase']),lambda:calls.append('wrong state'))
    assert calls==['state saved']


def test_failed_state_export_cannot_claim_a_complete_first_warning(tmp_path):
    from scripts.acsph_reference.qualification_screen import record_first_observation
    def fail():raise OSError('No checkpoint could be saved')
    with pytest.raises(OSError):
        record_first_observation(tmp_path,31,.31,dict(flags=['paired peak speed']),fail)
    assert not (tmp_path/'first-screen-observation.json').exists()
