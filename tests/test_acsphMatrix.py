"""Periodic extension must preserve BDF geometry and seam neighbors."""
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from acsph_reference.fluid_matrix import wrap_histories,make_plan
from run_fluidMatrix import make_plan as classic_plan
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions


def test_periodic_image_change_preserves_both_bdf_displacements():
    x=torch.tensor([[1.125,.125],[.25,.5]],dtype=torch.float64)
    previous=x-torch.tensor([.25,.125],dtype=x.dtype)
    older=previous-torch.tensor([.125,.0625],dtype=x.dtype)
    system=SimpleNamespace(state=SimpleNamespace(positions=x.clone()),positionsPrev=previous.clone(),positionsPrev2=older.clone())
    domain=SimpleNamespace(min=torch.zeros(2),max=torch.ones(2),periodic=torch.ones(2,dtype=torch.bool))
    wrap_histories(system,domain)
    assert system.state.positions[0,0]==.125
    assert torch.equal(system.state.positions-system.positionsPrev,x-previous)
    assert torch.equal(system.positionsPrev-system.positionsPrev2,previous-older)
    assert torch.equal(system.state.positions[1],x[1])


def test_matrix_keeps_full_endpoints_and_boundary_representations():
    plan=make_plan(classic_plan)
    expected = {
        ('tgv', 'periodic'): (256, 5.0),
        ('decayingVortices', 'periodic'): (192, 5.0),
        ('shearDecay', 'periodic'): (192, 2.0),
        ('boundedVortices', 'particles'): (128, 3.0),
        ('marrone31', 'particles'): (100, 2.45),
        ('sloshing', 'particles'): (200, 7.0),
        ('hydrostatic', 'particles'): (128, 4.0),
        ('englishWedge', 'particles'): (120, 4.0),
    }
    assert len(plan['rows']) == len(expected)
    assert len({r['id'] for r in plan['rows']}) == len(expected)
    assert {(r['test'], r['boundary']): (r['spec']['nx'], r['spec']['tLimit'])
            for r in plan['rows']} == expected
    assert all(r['scheme']=='artificialCompressible' and r['precision']=='float32' for r in plan['rows'])


def test_variant_marks_a_supplied_analytic_row_unsupported():
    def plan_with_analytic_row(schemes):
        plan = classic_plan(schemes)
        row = next(r for r in plan['rows'] if r['test'] == 'marrone31')
        plan['rows'] = [dict(row, boundary='analytic', skip=None)]
        return plan

    [row] = make_plan(plan_with_analytic_row)['rows']
    assert row['boundary'] == 'analytic'
    assert 'no qualified analytic-wall' in row['skip']


def test_periodic_reference_requires_live_neighbors_without_compaction():
    with pytest.raises(ValueError,match='live physical'):
        ExecutionOptions(Path('/tmp'),allow_periodic=True)
    with pytest.raises(ValueError,match='compaction'):
        ExecutionOptions(Path('/tmp'),allow_periodic=True,cell_membership='live',compact=True)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_periodic_seam_moments_match_unwrapped_pair(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from test_acsphReferenceSolver import fixture
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPH.modules.artificialCompressible import dyngpusphOperators as ops
    from copy import copy
    st,c,_=fixture([[.499,0.],[-.499,0.],[.499,.00075]],[0,0,0])
    for k,v in vars(st).items():
        if isinstance(v,torch.Tensor):setattr(st,k,v.to(device))
    c.device=torch.device(device)
    c.domain.min=c.domain.min.to(device);c.domain.max=c.domain.max.to(device);c.domain.periodic=c.domain.periodic.to(device)
    st.pressures[:]=torch.tensor([0.,100.,200.],device=device)
    st.velocities[:]=torch.tensor([[1.,-.1],[-1.,.2],[.5,.3]],device=device)
    c.domain.periodic[:]=True
    a=buildVerletList(st,c.domain,verletScale=c.verletScale,supportMode=SupportScheme.Gather,verbose=False)
    periodic=ops.moments(st,c,a)
    unwrapped=copy(st);unwrapped.positions=st.positions.clone();unwrapped.positions[1,0]+=1
    c2=copy(c);c2.domain=copy(c.domain);c2.domain.periodic=torch.zeros_like(c.domain.periodic)
    a2=buildVerletList(unwrapped,c2.domain,verletScale=c.verletScale,supportMode=SupportScheme.Gather,verbose=False)
    plain=ops.moments(unwrapped,c2,a2)
    assert periodic[2][0].norm()>0
    for actual,expected in zip(periodic,plain):torch.testing.assert_close(actual,expected,rtol=2e-3,atol=1e-3)
    from warpSPH.modules.artificialCompressible.dyngpusphShifting import shift_and_remap
    kwargs=dict(dt=.0001,lambdas=torch.full_like(st.pressures,.9),edges=torch.zeros_like(st.kinds),normals=torch.zeros_like(st.velocities),cohesion_angles=True)
    with pytest.raises(ValueError,match='reference path'):
        shift_and_remap(st,c,**kwargs)
    shifted=shift_and_remap(st,c,allow_periodic=True,**kwargs)
    expected=shift_and_remap(unwrapped,c2,**kwargs)
    assert shifted[0].norm()>0
    for actual,reference in zip(shifted,expected):
        torch.testing.assert_close(actual,reference,rtol=3e-3,atol=2e-3)



def test_matrix_series_is_pickle_free_with_initial_missing_metrics(tmp_path):
    import numpy as np
    from run_fluidMatrix import numeric_series
    rows=[dict(t=0.,iterations=None,exit=None),dict(t=1.,iterations=7,exit='full-residuals')]
    path=tmp_path/'series.npz';np.savez_compressed(path,**numeric_series(rows))
    with np.load(path,allow_pickle=False) as archive:
        assert set(archive.files)=={'t','iterations'}
        assert np.isnan(archive['iterations'][0]) and archive['iterations'][1]==7


def test_periodic_padded_wall_domain_keeps_wall_bounce():
    from test_acsphReferenceSolver import fixture
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from acsph_reference.fluid_matrix import configure,VARIANT
    st,config,_=fixture([[0.,0.]],[0])
    config.domain.periodic[:]=True
    sc=ArtificialCompressibleSPHConfig()
    ctx=SimpleNamespace(config=config,schemeConfig=sc)
    configure(ctx,dict(boundary='particles',acsph_variant=VARIANT),Path('/tmp/matrix-wall-test'))
    assert sc.acParams.wallBounceBack and sc.shiftProperties.active
    configure(ctx,dict(boundary='periodic',acsph_variant=VARIANT),Path('/tmp/matrix-periodic-test'))
    assert not sc.acParams.wallBounceBack and sc.shiftProperties.active


def test_hydrostatic_ablations_have_one_declared_change_and_fixed_controls():
    from acsph_reference.hydrostatic_ablation import make_plan as ablation_plan
    rows=ablation_plan()['rows'];base=rows[0]
    assert len(rows)==10 and base['acsph_variant']['cell_membership']=='live'
    for row in rows:
        assert row['precision']=='float32' and row['spec']==base['spec']
        assert row['qualification_stop_policy']==base['qualification_stop_policy']
        assert row['acsph_diagnostic']['capture_steps']==[1,10,30]
        count=sum(row['acsph_variant'][k]!=v for k,v in base['acsph_variant'].items())
        count+=sum(row['acsph_diagnostic'].get(k)!=v for k,v in base['acsph_diagnostic'].items() if k!='capture_steps')
        count+=len(set(row['acsph_diagnostic'])-set(base['acsph_diagnostic']))
        assert count==(0 if row is base else 1)


def test_diagnostic_observer_keeps_solve_input_and_result_identity(tmp_path):
    from acsph_reference.fluid_matrix import DiagnosticExecution
    marker=object();seen=[]
    class Options:
        output=tmp_path
        cell_membership='live'
        def solve(self,*args):seen.append(args);return marker
    observer=DiagnosticExecution(Options(),[])
    inputs=(object(),object(),object(),object())
    assert observer.solve(*inputs,verbose=True) is marker
    assert seen==[(*inputs,True)] and observer.cell_membership=='live'


@pytest.mark.parametrize('time,iterations,speed,screen_iterations,expected_flag', [
    (.5,25,1.,True,'iteration increase'),
    (.5,25,1.,False,None),
    (2.,200,3.,True,None),
])
def test_paired_screen_stops_declared_iteration_changes_only_inside_reference(
        tmp_path,monkeypatch,time,iterations,speed,screen_iterations,expected_flag):
    """A failed reference's last sample must not become a future-time bound."""
    import json
    from acsph_reference import fluid_matrix as matrix
    control=tmp_path/'control.jsonl'
    control.write_text(''.join(json.dumps(dict(t=t,maxVelocity=1.,pseudoIterations=10))+'\n' for t in (0.,1.)))
    state=SimpleNamespace(kinds=torch.zeros(1,dtype=torch.int32),masses=torch.ones(1),
                          velocities=torch.tensor([[speed,0.]]))
    system=SimpleNamespace(state=state,t=time,dtPrev=.01)
    sc=SimpleNamespace(_dyngpusphExecution=SimpleNamespace(trace_phases=False),_dyngpusphShift=torch.zeros(1),_dyngpusphSolveDiagnostics=dict(
        iterations=iterations,epsilonV=-6.,epsilonP=-5.,checkedV=-6.,checkedP=-5.,exitReason='full-residuals'))
    ctx=SimpleNamespace(config=SimpleNamespace(domain=SimpleNamespace(periodic=torch.zeros(2,dtype=torch.bool))),
        schemeConfig=sc,scratch=dict(acsphMatrixInitialKE=1.))
    row=dict(boundary='particles',acsph_peak_control=str(control),acsph_screen_overlap_only=True,
             acsph_screen_iterations=screen_iterations,
             qualification_stop_policy=dict(startupSteps=30,consecutivePostStartupCaps=50))
    captured=[];monkeypatch.setattr(matrix,'checkpoint',lambda *args:captured.append(args[2]))
    if expected_flag:
        with pytest.raises(RuntimeError,match=expected_flag):matrix.accepted(ctx,system,5,row,tmp_path)
        assert captured==[5]
        assert json.loads((tmp_path/'first-numerical-failure.json').read_text())['flags']==[expected_flag]
    else:
        matrix.accepted(ctx,system,5,row,tmp_path)
        assert not captured and not (tmp_path/'first-numerical-failure.json').exists()
