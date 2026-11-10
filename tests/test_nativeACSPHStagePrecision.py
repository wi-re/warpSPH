"""Diagnostic promotion preserves FP32 storage, topology and regularization."""
import copy
from dataclasses import replace
import math
import os
import pytest
import torch
from warpSPHCore import get_torch_precision
from warpSPH.modules.artificialCompressible.native import reference

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def setup_pair(monkeypatch, spacing):
    from test_acsphReferenceSolver import fixture
    from acsph_reference.diagnostic_state import map_tensors
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    state,config,adjacency=map_tensors(fixture([[0.,0.],[spacing,0.]],[0,0]),device=DEVICE)
    state.pressures[:]=state.pressures.new_tensor([0.,1.])
    return state,config,adjacency


def test_promoted_gradient_keeps_storage_precision_distance_floor(monkeypatch):
    if get_torch_precision()!=torch.float32:pytest.skip('FP32 storage diagnostic')
    state,config,adjacency=setup_pair(monkeypatch,1e-8)
    before=state.positions.clone();neighbors=adjacency.paddedJ.clone()
    actual=reference.moments(state,config,adjacency,compute_precision='float64')[2][0,0]
    distance=float(state.positions[1,0]);radius=float(state.supports[0]);q=distance/radius
    volume=float(state.masses[1])/float(state.densities[1])
    epsilon=float(torch.tensor(1e-7,dtype=torch.float32))
    expected=(distance/epsilon)*(20*q*(1-q)**3)*(7/math.pi/radius**3)*volume
    torch.testing.assert_close(actual,actual.new_tensor(expected),rtol=2e-6,atol=0)
    assert actual.dtype==torch.float32
    assert torch.equal(state.positions,before) and torch.equal(adjacency.paddedJ,neighbors)


def test_promoted_stage_matches_explicit_double_inputs_on_fixed_topology(monkeypatch):
    if get_torch_precision()!=torch.float32:pytest.skip('FP32 storage diagnostic')
    state,config,adjacency=setup_pair(monkeypatch,.000731)
    promoted=reference.moments(state,config,adjacency,compute_precision='float64')
    double=copy.copy(state)
    for name in ('positions','velocities','pressures','supports','densities','masses'):
        setattr(double,name,getattr(state,name).double())
    double_config=copy.copy(config)
    double_config.domain=replace(config.domain,min=config.domain.min.double(),max=config.domain.max.double())
    expected=reference.moments(double,double_config,adjacency)
    for actual,full in zip(promoted,expected):
        assert actual.dtype==torch.float32
        torch.testing.assert_close(actual,full.float(),rtol=0,atol=0)


def test_unknown_precision_is_rejected(monkeypatch):
    state,config,adjacency=setup_pair(monkeypatch,.000731)
    with pytest.raises(ValueError,match='compute precision'):
        reference.moments(state,config,adjacency,compute_precision='float16')


def test_partial_promotion_keeps_unnamed_channels_exact(monkeypatch):
    if get_torch_precision()!=torch.float32:pytest.skip('FP32 storage diagnostic')
    state,config,adjacency=setup_pair(monkeypatch,.000731)
    source=reference.moments(state,config,adjacency)
    double=reference.moments(state,config,adjacency,compute_precision='float64')
    for channels,indices in [('surface',(0,1)),('pressure',(2,3))]:
        partial=reference.moments(state,config,adjacency,compute_precision='float64',promote_channels=channels)
        for i,actual in enumerate(partial):
            torch.testing.assert_close(actual,(double if i in indices else source)[i],rtol=0,atol=0)


def test_raw_moment_observation_preserves_ordinary_fields(monkeypatch):
    state,config,adjacency=setup_pair(monkeypatch,.000731)
    ordinary=reference.moments(state,config,adjacency)
    observed=reference.moment_diagnostics(state,config,adjacency)
    for a,b in zip(ordinary,observed[:4]):torch.testing.assert_close(a,b,rtol=0,atol=0)
    # A single neighbour's color gradient and pressure-difference gradient
    # cancel for p_j-p_i=1 before matrix correction.
    torch.testing.assert_close(observed[4][0],-observed[7][0],rtol=0,atol=0)


def test_compensated_normal_recovers_centrosymmetric_zero(monkeypatch):
    if get_torch_precision()!=torch.float32:pytest.skip('FP32 cancellation regression')
    from test_acsphReferenceSolver import fixture
    from acsph_reference.diagnostic_state import map_tensors
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    positive=[[.0001*(i+1),.00009*(i%3+1)] for i in range(12)]
    points=[[0.,0.]]+positive+[[-x,-y] for x,y in positive]
    state,config,adjacency=map_tensors(fixture(points,[0]*len(points)),device=DEVICE)
    source=reference.moment_diagnostics(state,config,adjacency)
    repaired=reference.moment_diagnostics(state,config,adjacency,normal_sum='compensated')
    # Opposite pairs have exactly opposite FP32 contributions. Their true
    # normal sum is zero; checking that equilibrium avoids a trajectory oracle.
    torch.testing.assert_close(repaired[4][0],torch.zeros_like(repaired[4][0]),rtol=0,atol=0)
    torch.testing.assert_close(repaired[1][0],torch.zeros_like(repaired[1][0]),rtol=0,atol=0)
    for i in (0,2,3,5,6,7):torch.testing.assert_close(repaired[i],source[i],rtol=0,atol=0)
    assert all(t.dtype==torch.float32 for t in repaired)


def test_native_repaired_cone_contains_its_forward_axis(monkeypatch):
    state,config,adjacency=setup_pair(monkeypatch,.0005)
    normals=torch.zeros_like(state.positions);normals[:,0]=1
    lambdas=torch.full_like(state.pressures,.5)
    kwargs=dict(cell_positions=state.positions,source_cells=False,stable_distance=True)
    # Both precisions inherit the literal exclusion at exactly cosine=1.
    # The geometric repair must include the forward axis without including
    # the opposite direction, independently of moment-estimation errors.
    for precision in ('source','float64'):
        literal=reference.source_raw_surface(state,config,adjacency,lambdas,normals,
            compute_precision=precision,**kwargs)
        assert literal.tolist()==[1.,1.]
    repaired=reference.source_raw_surface(state,config,adjacency,lambdas,normals,
        normalized_angles=True,**kwargs)
    assert repaired.tolist()==[0.,1.]
