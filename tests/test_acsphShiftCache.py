"""Temporal consistency of the isolated source shifting-derivative cache."""
import pytest
import torch
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
from warpSPH.modules.artificialCompressible.referenceExecution.shift_history import source_shift_bdf
from pathlib import Path

@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_source_is_exact_and_zero_shift_derivative_decays(dtype):
    previous=torch.tensor([[.0001,-.0002],[0.,0.],[0.,0.]],dtype=dtype)
    recorded=torch.zeros_like(previous);cached=torch.full_like(previous,7.)
    active=torch.tensor([1.,0.,0.],dtype=dtype);kinds=torch.tensor([0,0,1])
    source=source_shift_bdf(recorded,previous,cached,10000.,active,kinds,'source')
    assert torch.equal(source,torch.where((active>0)[:,None],10000.*(recorded-previous),cached))
    first=source_shift_bdf(recorded,previous,cached,10000.,active,kinds,'decay')
    second=source_shift_bdf(recorded,recorded,first,12000.,torch.zeros_like(active),kinds,'decay')
    assert torch.equal(second[:2],torch.zeros_like(second[:2]))
    assert torch.equal(second[2],cached[2])
    frozen=source_shift_bdf(recorded,recorded,source,12000.,torch.zeros_like(active),kinds,'source')
    assert torch.equal(frozen,source)
    assert not torch.equal(frozen[0],second[0])


def test_unknown_cache_policy_rejected_and_option_is_explicit():
    with pytest.raises(ValueError,match='shift-cache'):
        ExecutionOptions(Path('/tmp/result'),shift_cache='unknown')
    assert ExecutionOptions(Path('/tmp/result')).shift_cache=='source'
