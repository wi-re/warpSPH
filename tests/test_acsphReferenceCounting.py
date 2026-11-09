"""Isolate remap-gradient counting from the shift generator and Taylor tensor."""
import pytest
import torch
from warpSPHCore import get_torch_precision
from warpSPH.systems.artificialCompressible import ArtificialCompressibleState
from warpSPH.configurations.simulationConfig import SimulationConfig
from warpSPH.utils.domain import buildDomainDescription
from warpSPH.modules.artificialCompressible.dyngpusphShifting import shift_and_remap


def pair(wall=False):
    dtype=get_torch_precision();x=torch.tensor([[0.,0.],[.000375 if wall else .00075,0.]],dtype=dtype)
    st=ArtificialCompressibleState(positions=x,velocities=torch.tensor([[0.,0.],[2.,3.]],dtype=dtype),
        pressures=torch.tensor([100.,2100.],dtype=dtype),supports=torch.full((2,),.003,dtype=dtype),
        densities=torch.full((2,),1000.,dtype=dtype),masses=torch.full((2,),.0005625,dtype=dtype),
        kinds=torch.tensor([0,1 if wall else 0],dtype=torch.int32),materials=torch.zeros(2,dtype=torch.int32),
        UIDs=torch.arange(2,dtype=torch.int32),UIDcounter=2)
    config=SimulationConfig(device=torch.device('cpu'),dtype=dtype,dim=2,dx=.00075,
        domain=buildDomainDescription(l=1.,dim=2,periodic=False,device='cpu',dtype=dtype))
    kwargs=dict(dt=1e-5,lambdas=torch.full((2,),.7,dtype=dtype),edges=torch.zeros(2,dtype=dtype),normals=torch.tensor([[0.,1.],[0.,1.]],dtype=dtype))
    return st,config,kwargs


def test_gradientCountingLeavesDisplacementAndNonremapIntermediatesExact():
    s,c,k=pair();source=shift_and_remap(s,c,pair_multiplicity=3,**k)
    repaired=shift_and_remap(s,c,pair_multiplicity=3,remap_multiplicity=1,**k)
    for i in [0,1,4,7]:assert torch.equal(source[i],repaired[i])
    assert torch.count_nonzero(source[5])>0 and torch.count_nonzero(source[6])>0
    torch.testing.assert_close(repaired[5]*3,source[5],rtol=2e-6,atol=1e-3)
    torch.testing.assert_close(repaired[6]*3,source[6],rtol=2e-6,atol=1e-3)
    # Counting repair alone must not introduce the absent cross derivative.
    assert source[3][0,1]==repaired[3][0,1]==s.velocities[0,1]
    assert source[3][0,0]!=repaired[3][0,0]


def test_collisionCountingChangesTheDeclaredMassWeightedSumOnly():
    s,c,k=pair(wall=True);source=shift_and_remap(s,c,pair_multiplicity=3,remap_multiplicity=3,**k)
    repaired=shift_and_remap(s,c,pair_multiplicity=1,remap_multiplicity=3,**k)
    # Wall-only row returns the collision displacement before Taylor remap.
    expected=s.positions.new_tensor([-.0003*3/4,0.])
    torch.testing.assert_close(source[0][0],expected,rtol=2e-6,atol=1e-10)
    torch.testing.assert_close(repaired[0][0],s.positions.new_tensor([-.0003/2,0.]),rtol=2e-6,atol=1e-10)
    assert torch.equal(source[5],repaired[5]) and torch.equal(source[6],repaired[6])
    assert torch.equal(source[2],repaired[2]) and torch.equal(source[3],repaired[3])


def test_existingPairMultiplicityApiStillSelectsBothCounts():
    s,c,k=pair()
    for count in [1,3]:
        implicit=shift_and_remap(s,c,pair_multiplicity=count,**k)
        explicit=shift_and_remap(s,c,pair_multiplicity=count,remap_multiplicity=count,**k)
        assert all(torch.equal(a,b) for a,b in zip(implicit,explicit))
    with pytest.raises(ValueError):shift_and_remap(s,c,pair_multiplicity=3,remap_multiplicity=0,**k)
