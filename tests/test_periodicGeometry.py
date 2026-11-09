"""Frontend motion and position wrappers retain the Core geometry contract."""
from types import SimpleNamespace
import os
import pytest
import torch

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('wrapper',['public','meshless','dfsph'])
def test_position_wrappers_preserve_local_coordinate_bits(dtype,dim,wrapper):
    from warpSPH.math import getPeriodicPositions
    from warpSPH.modules.meshless.context import wrap
    from warpSPH.modules.dfsph.composition import wrapPositions
    function={'public':getPeriodicPositions,'meshless':wrap,'dfsph':wrapPositions}[wrapper]
    a=torch.tensor(.25,dtype=dtype,device=DEVICE)
    b=torch.nextafter(a,torch.full_like(a,float('inf')))
    positions=torch.stack((a,b,a+2,-a-2))[:,None].expand(-1,dim).clone()
    flags=torch.tensor([True,False,True][:dim],device=DEVICE)
    domain=SimpleNamespace(min=positions.new_full((dim,),-.5),max=positions.new_full((dim,),.5),periodic=flags)
    actual=function(positions,domain)
    assert torch.equal(actual[:2],positions[:2])
    assert torch.equal(actual[:,~flags],positions[:,~flags])
    assert torch.equal(actual[2:,flags],positions.new_tensor([.25,-.25])[:,None].expand(-1,int(flags.sum())))


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('dim',[1,2,3])
def test_coverage_motion_counts_local_ulp_displacement(dtype,dim):
    from warpSPH.evaluation.coverage import _motion
    anchor=torch.full((1,dim),.25,dtype=dtype,device=DEVICE)
    current=anchor.clone();current[0,0]=torch.nextafter(anchor[0,0],anchor.new_tensor(float('inf')))
    domain=SimpleNamespace(min=anchor.new_full((dim,),-.5),max=anchor.new_full((dim,),.5),periodic=torch.ones(dim,dtype=torch.bool,device=DEVICE))
    assert torch.equal(_motion(current,anchor,domain),2*(current[0,0]-anchor[0,0]))


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_meshless_position_update_preserves_existing_bound_products(dtype,monkeypatch):
    import warpSPH.systems.meshless as module
    x=torch.tensor([[.75]],dtype=dtype,device=DEVICE,requires_grad=True)
    lo=torch.tensor([-.5],dtype=dtype,device=DEVICE,requires_grad=True)
    hi=torch.tensor([.5],dtype=dtype,device=DEVICE,requires_grad=True)
    system=SimpleNamespace(state=SimpleNamespace(positions=x),domain=SimpleNamespace(min=lo,max=hi,periodic=torch.ones(1,dtype=torch.bool,device=DEVICE)))
    monkeypatch.setattr(module,'update_position',lambda *a,**kw:None)
    module.MeshlessSystem.apply_position_update(system,None,None)
    system.state.positions.sum().backward()
    for actual,expected in [(x.grad,torch.ones_like(x)),(lo.grad,torch.ones_like(lo)),(hi.grad,-torch.ones_like(hi))]:
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
