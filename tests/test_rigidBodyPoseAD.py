"""Live rigid pose and history; no resampling of the body's rest geometry."""
import os
import pytest
import torch
from torch.autograd import forward_ad
from warpSPH.rigidBody.transformation import getTransformationMatrix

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
        # The integrator's forward-Euler update of the state's pose rows.
        pose=torch.cat((args[0],args[1].reshape(1)))
        velocity=torch.cat((args[2],args[3].reshape(1)))
        outputs=[]
        for _ in range(3):
            pose=pose+.02*velocity
            outputs.append((points@getTransformationMatrix(pose).T)[:,:2])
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


@pytest.mark.skipif(DEVICE!='cuda',reason='CUDA graph replay requires CUDA')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_pose_changed_input_cuda_graph_products(dtype):
    values=(torch.tensor([.23,-.17],device=DEVICE,dtype=dtype,requires_grad=True),
            torch.tensor(.31,device=DEVICE,dtype=dtype,requires_grad=True),
            torch.tensor([.07,-.03],device=DEVICE,dtype=dtype,requires_grad=True),
            torch.tensor(.12,device=DEVICE,dtype=dtype,requires_grad=True))
    directions=tuple(torch.full_like(t,.13+.07*k) for k,t in enumerate(values))
    points=torch.tensor([[.2,.1,1.],[-.13,.27,1.]],device=DEVICE,dtype=dtype)
    seed=torch.tensor([[.7,-.3],[.2,.5]],device=DEVICE,dtype=dtype)
    def run(args):
        # The integrator's forward-Euler update of the state's pose rows.
        pose=torch.cat((args[0],args[1].reshape(1)))
        velocity=torch.cat((args[2],args[3].reshape(1)))
        outputs=[]
        for _ in range(3):
            pose=pose+.02*velocity
            outputs.append((points@getTransformationMatrix(pose).T)[:,:2])
        return sum(outputs)
    def products():
        output=run(values)
        bars=torch.autograd.grad(output,values,seed)
        with forward_ad.dual_level():
            dual=run(tuple(forward_ad.make_dual(t,d) for t,d in zip(values,directions)))
            tangent=forward_ad.unpack_dual(dual).tangent
        return output,*bars,tangent
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):products()
    stream.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=products()
    originals=tuple(t.detach().clone() for t in values)
    tolerance=2e-6 if dtype==torch.float32 else 2e-13
    for displacement in (.07,-.11):
        with torch.no_grad():
            for t,initial in zip(values,originals):t.copy_(initial+displacement)
        graph.replay();torch.cuda.synchronize()
        expected=products()
        for actual,reference in zip(captured,expected):torch.testing.assert_close(actual,reference,atol=tolerance,rtol=tolerance)
