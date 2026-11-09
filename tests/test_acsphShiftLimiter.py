"""The adjusted limiter is a continuous cap of the emitted displacement."""
import pytest
import torch
import warp as wp
from warpSPHCore.type_config import scalar_t
from warpSPH.modules.artificialCompressible.dyngpusphShifting import vec2,regularization_vector

@wp.kernel
def evaluate(values:wp.array(dtype=vec2),beta0:scalar_t,beta:scalar_t,source:wp.array(dtype=vec2),adjusted:wp.array(dtype=vec2)):
    i=wp.tid()
    source[i]=regularization_vector(values[i],scalar_t(1.),beta0,beta,scalar_t(4.),False)
    adjusted[i]=regularization_vector(values[i],scalar_t(1.),beta0,beta,scalar_t(4.),True)


def apply(values,beta0=64.,beta=1.):
    values=torch.tensor(values,dtype=torch.float32);a=torch.empty_like(values);b=torch.empty_like(values)
    wp.launch(evaluate,dim=len(values),inputs=[wp.from_torch(values,dtype=vec2),scalar_t(beta0),scalar_t(beta),wp.from_torch(a,dtype=vec2),wp.from_torch(b,dtype=vec2)],device='cpu')
    return values,a,b


def test_surface_limiter_removes_interior_threshold_jump_and_caps_actual_vector():
    c,a,b=apply([[.03125*(1-.001),0.],[.03125*(1+.001),0.],[1.,0.],[4.,0.],[0.,0.]])
    assert a[1].norm()/a[0].norm()>63
    assert float(b[1].norm()/b[0].norm())<1.003
    expected=c*torch.minimum(torch.ones(len(c)),2/c.norm(dim=-1).clamp_min(1e-30))[:,None]
    torch.testing.assert_close(b,expected,rtol=2e-6,atol=1e-8)
    assert torch.all(b.norm(dim=-1)<=2.)


def test_interior_limiter_and_zero_direction_remain_exact():
    _,a,b=apply([[.001,0.],[.01,.02],[2.,3.],[0.,0.]],beta=64.)
    assert torch.equal(a,b)
