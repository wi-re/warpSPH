"""Minimum-image equivalence and preservation of local pair separations."""
import torch
import warp as wp
from warpSPHCore import get_torch_precision
from warpSPHCore.type_config import scalar_t
from warpSPHCore.math.wp_distance import moduloDistanceComponent
from warpSPH.modules.artificialCompressible.pairGeometry import stable_component

@wp.kernel
def evaluate(x:wp.array(dtype=scalar_t),y:wp.array(dtype=scalar_t),periodic:wp.bool,old:wp.array(dtype=scalar_t),stable:wp.array(dtype=scalar_t)):
    i=wp.tid();old[i]=moduloDistanceComponent(x[i],y[i],periodic,scalar_t(-.5),scalar_t(.5))
    stable[i]=stable_component(x[i],y[i],periodic,scalar_t(-.5),scalar_t(.5))

def apply(x,y,periodic=True):
    x=torch.as_tensor(x,dtype=get_torch_precision());y=torch.as_tensor(y,dtype=x.dtype);a=torch.empty_like(x);b=torch.empty_like(x)
    wp.launch(evaluate,dim=x.numel(),inputs=[wp.from_torch(x),wp.from_torch(y),periodic,wp.from_torch(a),wp.from_torch(b)],device='cpu');return x,y,a,b

def test_local_ulp_separation_is_exact_and_antisymmetric():
    a=torch.tensor(.25,dtype=get_torch_precision());b=torch.nextafter(a,torch.full_like(a,float('inf')))
    x,y,old,stable=apply([b,a],[a,b])
    assert torch.equal(stable,x-y) and stable.sum()==0
    # Shared Core now carries the framework repair. Preserve the historical
    # half-box recentering as an explicit negative control, not an assertion
    # that the current dependency must still contain the defect.
    assert torch.equal(old,x-y) and old.sum()==0
    legacy=torch.remainder((x-y)+.5,1.)-.5
    assert not torch.equal(legacy,x-y) and legacy.sum()!=0

def test_wrapped_multi_image_and_half_box_convention():
    x,y,old,stable=apply([.49,-.49,2.25,-2.25,.5,-.5],[ -.49,.49,-.125,.125,0.,0.])
    expected=x.double()-y.double();expected-=torch.floor(expected+.5)
    torch.testing.assert_close(stable.double(),expected,rtol=0,atol=2*torch.finfo(x.dtype).eps)
    assert stable[-1]==-.5 and stable[-2]==-.5

def test_nonperiodic_remains_direct_subtraction():
    x,y,old,stable=apply([.4,-.4,2.],[.39,-.39,-2.],False)
    assert torch.equal(stable,old) and torch.equal(stable,x-y)
