"""Periodic image changes must preserve the compensated physical position."""
from types import SimpleNamespace
import pytest
import torch
from scripts.acsph_reference.fluid_matrix import wrap_histories


def setup():
    length=torch.tensor([6.2831854820251465,2.],dtype=torch.float32)
    x=torch.tensor([[-.000013, .3],[float(length[0])+.000013,.7],[3.,.9]],dtype=torch.float32)
    low=torch.tensor([[3e-13,4e-9],[-2e-13,-8e-9],[5e-8,7e-9]],dtype=torch.float32)
    system=SimpleNamespace(state=SimpleNamespace(positions=x),positionLow=low,
        positionsPrev=x-.01,positionsPrev2=x-.02,positionStep=torch.ones_like(x)*.01)
    domain=SimpleNamespace(min=torch.zeros(2),max=length,periodic=torch.tensor([True,False]))
    return system,domain


def test_compensated_wrap_preserves_physical_position_in_fp32():
    s,d=setup();x=s.state.positions.clone();low=s.positionLow.clone();prev=s.positionsPrev.clone();step=s.positionStep.clone()
    offset=torch.tensor([[float(d.max[0]),0.],[-float(d.max[0]),0.],[0.,0.]],dtype=torch.float32)
    exact=x.double()+low.double()+offset.double()
    wrap_histories(s,d,policy='compensated')
    error=(s.state.positions.double()+s.positionLow.double()-exact).abs()
    assert float(error.max())<2e-14
    assert s.state.positions.dtype==s.positionLow.dtype==torch.float32
    assert torch.equal(s.positionsPrev,prev+offset)
    assert torch.equal(s.positionStep,step)  # Image changes are not physical motion.
    assert torch.equal(s.state.positions[2],x[2])
    assert torch.equal(s.positionLow[2],low[2])


def test_source_wrap_retains_the_documented_rounding_loss():
    s,d=setup();x=s.state.positions.double()+s.positionLow.double()
    wrap_histories(s,d)
    expected=x.clone();expected[0,0]+=d.max[0].double();expected[1,0]-=d.max[0].double()
    assert float((s.state.positions.double()+s.positionLow.double()-expected).abs().max())>1e-8


def test_compensated_wrap_rejects_unqualified_multiple_box_crossing():
    s,d=setup();s.state.positions[0,0]=-2.1*d.max[0]
    with pytest.raises(ValueError,match='single-image'):
        wrap_histories(s,d,policy='compensated')
