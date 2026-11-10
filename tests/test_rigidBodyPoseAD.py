"""Live rigid pose and history; no resampling of the body's rest geometry."""
import os
from types import SimpleNamespace
import pytest
import torch
from torch.autograd import forward_ad
from warpSPH.rigidBody.transformation import getTransformationMatrix
from warpSPH.rigidBody.integrate import integrateRigidBody

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')

@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('angle_shape',[(),(1,)])
def test_pose_products_and_prescribed_history(dtype,angle_shape):
    center=torch.tensor([.23,-.17],device=DEVICE,dtype=dtype,requires_grad=True)
    angle=torch.full(angle_shape,.31,device=DEVICE,dtype=dtype,requires_grad=True)
    velocity=torch.tensor([.07,-.03],device=DEVICE,dtype=dtype,requires_grad=True)
    omega=torch.full(angle_shape,.12,device=DEVICE,dtype=dtype,requires_grad=True)
    values=(center,angle,velocity,omega)
    points=torch.tensor([[.2,.1,1.],[-.13,.27,1.]],device=DEVICE,dtype=dtype)
    seed=torch.tensor([[.7,-.3],[.2,.5]],device=DEVICE,dtype=dtype)
    def run(args):
        body=SimpleNamespace(centerOfMass=args[0],orientation=args[1],linearVelocity=args[2],angularVelocity=args[3])
        outputs=[]
        for _ in range(3):
            body=integrateRigidBody(body,0,0,.02)
            outputs.append((points@getTransformationMatrix(body).T)[:,:2])
        return sum(outputs)
    output=run(values)
    # Independent world-coordinate equations with the same finite Euler history.
    explicit=0
    for step in (1,2,3):
        theta=(angle+step*.02*omega).reshape(())
        x,y=points[:,0],points[:,1]
        explicit=explicit+torch.stack((x*theta.cos()-y*theta.sin(),x*theta.sin()+y*theta.cos()),1)+center+step*.02*velocity
    tolerance=2e-6 if dtype==torch.float32 else 2e-14
    torch.testing.assert_close(output,explicit,atol=tolerance,rtol=tolerance)
    bars=torch.autograd.grad(output,values,seed,retain_graph=True)
    independent=torch.autograd.grad(explicit,values,seed)
    for actual,expected in zip(bars,independent):torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
    directions=tuple(torch.full_like(t,.13+.07*k) for k,t in enumerate(values))
    with forward_ad.dual_level():
        dual=run(tuple(forward_ad.make_dual(t,d) for t,d in zip(values,directions)))
        tangent=forward_ad.unpack_dual(dual).tangent
    torch.testing.assert_close((tangent*seed).sum(),sum((b*d).sum() for b,d in zip(bars,directions)),atol=tolerance,rtol=tolerance)
    epsilon=1e-3 if dtype==torch.float32 else 1e-5
    with torch.no_grad():fd=((run(tuple(t+epsilon*d for t,d in zip(values,directions)))-run(tuple(t-epsilon*d for t,d in zip(values,directions))))*seed).sum()/(2*epsilon)
    torch.testing.assert_close(fd,sum((b*d).sum() for b,d in zip(bars,directions)),atol=3e-4 if dtype==torch.float32 else 1e-10,rtol=3e-4 if dtype==torch.float32 else 1e-10)
