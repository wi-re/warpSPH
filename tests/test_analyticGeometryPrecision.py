"""Source geometry precision without cached conversions; live bounds stay live.

Tiny algebra/capture fixtures intentionally omit trajectory video.
"""
import os
from types import SimpleNamespace as NS
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from warpSPHBoundaries.scene.scene import BoxRep,Body,SurfaceRep
from warpSPHBoundaries.scene.fixedadj import fixed_topology

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')
class NoDouble(TorchDispatchMode):
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        leaves,_=tree_flatten((args,kwargs or {}))
        assert not any(isinstance(t,torch.Tensor) and t.dtype==torch.float64 for t in leaves),func
        out=func(*args,**(kwargs or {}));leaves,_=tree_flatten(out)
        assert not any(isinstance(t,torch.Tensor) and t.dtype==torch.float64 for t in leaves),func
        return out


def test_fp32_construction_including_cold_topology():
    with NoDouble():
        rep=BoxRep((-.5,-.5),(.5,.5),dtype=torch.float32).to(DEVICE)
        body=Body(reps=[rep],dtype=torch.float32)
        body.center=body.center.to(DEVICE)
        body.angle=body.center.new_tensor(.125)
        body.pose.R;body.obb()
        surf=rep.surface()
        assert surf.vertices.dtype==torch.float32
        x=torch.tensor([[0.,0.],[.5,.5],[.51,0.]],device=DEVICE,dtype=torch.float32)
        out=fixed_topology(surf,x,x.new_full((3,),.125),torch.ones(3,device=DEVICE,dtype=torch.bool),.125,dtype=torch.float32)
    torch.testing.assert_close(out.ind,x.new_tensor([1.,.25,0.]),rtol=0,atol=6e-8)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_live_surface_products(dtype):
    rep=BoxRep((-.5,-.25),(.5,.25),dtype=dtype).to(DEVICE)
    lo=rep.lo.requires_grad_();hi=rep.hi.requires_grad_()
    surface=rep.surface();assert surface.vertices.dtype==dtype
    weights=torch.cos(torch.arange(8,device=DEVICE,dtype=dtype)).reshape(4,2)
    reverse=torch.autograd.grad(surface.vertices,(lo,hi),weights)
    direction=(lo.new_tensor([.03,-.02]),hi.new_tensor([.02,.01]))
    with torch.autograd.forward_ad.dual_level():
        rep.lo=torch.autograd.forward_ad.make_dual(lo,direction[0]);rep.hi=torch.autograd.forward_ad.make_dual(hi,direction[1])
        primal,tangent=torch.autograd.forward_ad.unpack_dual(rep.surface().vertices)
    torch.testing.assert_close(primal,surface.vertices,rtol=0,atol=0)
    reference=torch.stack((direction[0],torch.stack((direction[1][0],direction[0][1])),direction[1],torch.stack((direction[0][0],direction[1][1]))))
    torch.testing.assert_close(tangent,reference,rtol=0,atol=0)
    torch.testing.assert_close(sum((g*d).sum() for g,d in zip(reverse,direction)),(weights*tangent).sum(),rtol=4e-5 if dtype==torch.float32 else 3e-14,atol=4e-6 if dtype==torch.float32 else 2e-16)


def test_legacy_defaults_and_explicit_wider_controls():
    rep=BoxRep((-.5,-.25),(.5,.25));assert rep.lo.dtype==torch.float64
    assert rep.surface().vertices.dtype==torch.float64
    assert Body().center.dtype==torch.float64
    typed=BoxRep((-.5,-.25),(.5,.25),dtype=torch.float32)
    typed.hi=typed.hi.double().requires_grad_()
    assert typed.surface().vertices.dtype==torch.float64
    body=Body(dtype=torch.float32)
    body.angle=torch.tensor(.125,dtype=torch.float64,requires_grad=True)
    assert body.pose.R.dtype==torch.float64
    assert torch.autograd.grad(body.pose.R.sum(),body.angle)[0] is not None
    from warpSPH.caseUtils.weaklyCompressible import analyticBoxDtype
    assert analyticBoxDtype(NS(analyticPeriodicWalls=True),torch.float32)==torch.float64
    assert analyticBoxDtype(NS(),torch.float32,False)==torch.float64


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA capture')
def test_fp32_bound_buffers_replay():
    rep=BoxRep((-.5,-.25),(.5,.25),dtype=torch.float32).to(DEVICE)
    rep.surface();rep.lo.requires_grad_();rep.hi.requires_grad_();torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=rep.surface().vertices
    with torch.no_grad():rep.hi.add_(.03125);rep.lo.sub_(.015625)
    graph.replay()
    torch.testing.assert_close(out,rep.surface().vertices,rtol=0,atol=0)
