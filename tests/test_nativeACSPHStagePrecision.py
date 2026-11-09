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
