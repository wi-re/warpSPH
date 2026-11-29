"""Graph side effects retain their device storage across diagnostic snapshots."""
from dataclasses import dataclass
from types import SimpleNamespace
import gc
import weakref
import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA graph runtime')


@pytest.mark.parametrize('side_stream',[False,True])
def test_rhs_graph_retains_and_rebinds_external_output_storage(side_stream):
    from warpSPH.utils.cudaGraph import GraphedStateFunction
    @dataclass
    class Update:
        value:torch.Tensor
    holder=SimpleNamespace(load=torch.zeros((8,2),device='cuda'))
    state=SimpleNamespace(state=SimpleNamespace(positions=torch.ones((8,2),device='cuda')),adjacency=None)
    config=SimpleNamespace(output=holder)
    def function(system,dt,unused,config):
        owner=config.output
        owner.load.copy_(system.state.positions*dt)
        return Update(owner.load*2),None,system.state
    def outputs(system,dt,unused,config):
        return [(config.output,'load',config.output.load)]
    graph=GraphedStateFunction(function,'external output regression',externalOutputs=outputs)
    original=weakref.ref(holder.load)
    graph(state,.25,None,config)
    holder.load=torch.full_like(holder.load,19.)  # a prior step's diagnostic view
    gc.collect()
    assert original() is not None
    state.state.positions.mul_(3.)
    stream=torch.cuda.Stream() if side_stream else torch.cuda.current_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        update,_,_=graph(state,.25,None,config)
    torch.cuda.current_stream().wait_stream(stream)
    assert holder.load is original()
    torch.testing.assert_close(holder.load,torch.full_like(holder.load,.75),rtol=0,atol=0)
    torch.testing.assert_close(update.value,torch.full_like(holder.load,1.5),rtol=0,atol=0)
