"""The FP64 diagnostic gradient preserves the existing Wendland2 formula."""
import math
import torch
import warp as wp
from warpSPHCore import KernelFunctions,get_torch_precision
from warpSPHCore.type_config import scalar_t
from warpSPHCore.kernels.gradient import sphGradient_2D
from warpSPH.modules.artificialCompressible.referenceExecution.precision import wendland2_gradient64,vec2

@wp.kernel
def compare(r:wp.array(dtype=vec2),R:scalar_t,eps:wp.float64,
            native:wp.array(dtype=vec2),high:wp.array(dtype=wp.vec2d)):
    i=wp.tid()
    native[i]=sphGradient_2D(r[i],R,wp.static(KernelFunctions.Wendland2.value))
    high[i]=wendland2_gradient64(wp.vec2d(wp.float64(r[i][0]),wp.float64(r[i][1])),wp.float64(R),eps)


def evaluate(values):
    dtype=get_torch_precision();r=torch.tensor(values,dtype=dtype)
    R=torch.tensor(.003,dtype=dtype);native=torch.empty_like(r);high=torch.empty(r.shape,dtype=torch.float64)
    epsilon=1e-7 if dtype==torch.float32 else 1e-15
    wp.launch(compare,dim=len(r),inputs=[wp.from_torch(r,dtype=vec2),scalar_t(float(R)),wp.float64(epsilon),wp.from_torch(native,dtype=vec2),wp.from_torch(high,dtype=wp.vec2d)],device='cpu')
    return r,R,native,high


def test_gradient_matches_native_formula_including_zero_cutoff_and_native_epsilon():
    r,R,native,high=evaluate([[0.,0.],[1e-8,0.],[.0003,.0004],[.002,.001],[.003,0.],[.004,0.]])
    tolerance=3e-6 if r.dtype==torch.float32 else 3e-14
    torch.testing.assert_close(high,native.double(),rtol=tolerance,atol=1e-14)
    assert torch.equal(high[0],torch.zeros(2,dtype=torch.float64)) and torch.equal(high[-1],high[0])


def test_gradient_matches_independent_derivative_of_kernel_value():
    r,R,_,high=evaluate([[.0003,.0004],[.001,.0005],[.002,.001]])
    x=r.double().requires_grad_(True);q=x.norm(dim=-1)/R.double()
    W=(7/math.pi)/R.double().square()*(1-q)**4*(1+4*q)
    reference=torch.autograd.grad(W.sum(),x)[0]
    torch.testing.assert_close(high,reference,rtol=2e-13,atol=1e-13)
