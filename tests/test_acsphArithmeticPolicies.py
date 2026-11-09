"""Isolate local quadrature arithmetic without changing field precision/physics."""
from copy import copy
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
from warpSPH.modules.artificialCompressible.referenceExecution.precision import pressure_balance,geometry_coordinates


@pytest.mark.parametrize('mode',['sum64','pair64','gradient64'])
def test_zero_pressure_leaves_body_force_exact_and_input_fields_unchanged(mode):
    from test_acsphReferenceSolver import fixture
    st,c,a=fixture([[0.,0.],[.00075,0.],[0.,.00075]],[0,0,1])
    before=st.positions.clone();g=torch.tensor([[0.,-9.81],[1.,-2.],[3.,-4.]],dtype=st.positions.dtype)
    actual=pressure_balance(st,c,a,g,mode)
    assert actual.shape==g.shape and actual.dtype==st.positions.dtype
    assert torch.equal(actual,g) and torch.equal(st.positions,before)
    assert st.pressures.count_nonzero()==0


@pytest.mark.parametrize('mode',['sum64','pair64','gradient64'])
def test_pressure_acceleration_is_invariant_to_consistent_density_mass_pressure_scaling(mode):
    from test_acsphReferenceSolver import fixture
    st,c,a=fixture([[0.,0.],[.00075,0.],[0.,.00075]],[0,0,1])
    st.pressures[:]=torch.tensor([1.,2.,3.]);g=torch.zeros_like(st.positions)
    reference=pressure_balance(st,c,a,g,mode)
    scaled=copy(st);scaled.densities=4*st.densities;scaled.masses=4*st.masses;scaled.pressures=4*st.pressures
    actual=pressure_balance(scaled,c,a,g,mode)
    torch.testing.assert_close(actual,reference,rtol=1e-6,atol=1e-8)
    assert reference.norm()>0 and actual.dtype==st.pressures.dtype


def test_geometry_rounding_changes_only_operator_coordinates():
    origin=torch.full((2,2),.5,dtype=torch.float64);q=torch.full_like(origin,1e-9)
    p=NS(positionOrigin=origin,positionLow=torch.zeros_like(origin))
    full=geometry_coordinates(p,q,'source');rounded=geometry_coordinates(p,q,'float32')
    assert torch.equal(rounded,origin) and torch.all(full>origin)
    assert torch.equal(q,torch.full_like(q,1e-9))
    with pytest.raises(ValueError,match='FP64'):
        geometry_coordinates(NS(positionOrigin=origin.float(),positionLow=origin.float()*0),q.float(),'float32')


def test_bad_precision_policy_is_rejected():
    with pytest.raises(ValueError,match='precision diagnostic'):
        ExecutionOptions(Path('/tmp'),pressure_balance='bad')
