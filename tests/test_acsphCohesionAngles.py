"""Q1b angle validity, separate from the cohesion model and cone repair."""
from pathlib import Path
import math
import pytest
import torch
import warp as wp
from warpSPHCore import scalar_t
from warpSPH.modules.artificialCompressible.dyngpusphShifting import vec2, cohesion_pair_angle, shift_and_remap
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions


@wp.kernel
def angles(a:wp.array(dtype=vec2),b:wp.array(dtype=vec2),source:wp.array(dtype=scalar_t),fixed:wp.array(dtype=scalar_t)):
    i=wp.tid()
    source[i]=cohesion_pair_angle(a[i],b[i],False)
    fixed[i]=cohesion_pair_angle(a[i],b[i],True)


def test_anglesAreScaleInvariantAndInvalidDirectionsVetoRatherThanCertifyAlignment():
    a=torch.tensor([[2.,0.],[2.,0.],[1e-30,0.],[1e30,0.],[0.,0.],[float('nan'),0.],[float('inf'),0.],[1.,0.]])
    b=torch.tensor([[2.,0.],[-2.,0.],[1e-30,0.],[1e30,0.],[1.,0.],[1.,0.],[1.,0.],[0.,1.]])
    source=torch.empty(len(a));fixed=torch.empty_like(source)
    wp.launch(angles,dim=len(a),inputs=[wp.from_torch(a,dtype=vec2),wp.from_torch(b,dtype=vec2),wp.from_torch(source),wp.from_torch(fixed)],device='cpu')
    torch.testing.assert_close(fixed,torch.tensor([0.,math.pi,0.,0.,math.pi,math.pi,math.pi,math.pi/2]),rtol=1e-6,atol=1e-6)
    assert source[1]==0 and source[2]>1 and source[4]>1 and source[5]==0


def test_scaledOpposedPairActivatesVetoWithoutChangingAnyGradientOrAverage():
    from test_acsphReferenceCounting import pair
    state,config,kwargs=pair()
    state.velocities.zero_()  # Isolate cohesion from Michel velocity-scale shift.
    kwargs.update(lambdas=torch.tensor([.7,.8]),edges=torch.tensor([0.,1.]),normals=torch.tensor([[2.,0.],[-2.,0.]]))
    source=shift_and_remap(state,config,pair_multiplicity=3,**kwargs)
    repaired=shift_and_remap(state,config,pair_multiplicity=3,cohesion_angles=True,**kwargs)
    assert torch.linalg.vector_norm(source[0][0])>0
    assert torch.equal(repaired[0][0],torch.zeros(2))
    assert all(torch.equal(source[i],repaired[i]) for i in [4,5,6,7])
    assert not torch.equal(source[2],repaired[2])  # Same pressure remap applied to changed shift.
    assert torch.equal(source[3],repaired[3])  # Zero velocity field stays zero.


def test_defaultPreservesSourceAndPolicyIsValidated():
    from test_acsphReferenceCounting import pair
    state,config,kwargs=pair()
    default=shift_and_remap(state,config,**kwargs)
    explicit=shift_and_remap(state,config,cohesion_angles=False,**kwargs)
    assert all(torch.equal(x,y) for x,y in zip(default,explicit))
    with pytest.raises(ValueError,match='cohesion-angle'):
        ExecutionOptions(Path('/tmp/angle-test'),cohesion_angles='bad')
