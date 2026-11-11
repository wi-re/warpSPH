"""Existing no-penetration impulse: FP32 fields, independent products and replay."""
import os
import pytest
import torch
from warpSPH.modules.analyticBoundary.noPenetration import _normalImpulse
from torch.utils._python_dispatch import TorchDispatchMode

class NoDouble(TorchDispatchMode):
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        from torch.utils._pytree import tree_flatten
        inputs,_=tree_flatten((args,kwargs or {}))
        assert not any(isinstance(v,torch.Tensor) and v.dtype==torch.float64 for v in inputs),func
        result=func(*args,**(kwargs or {}));outputs,_=tree_flatten(result)
        assert not any(isinstance(v,torch.Tensor) and v.dtype==torch.float64 for v in outputs),func
        return result

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def values():
    n=torch.tensor([[1.,0.],[.6,.8],[-1.,0.],[0.,-1.],[1.,0.],[0.,1.]],device=DEVICE,dtype=torch.float32)
    w=torch.sin(torch.arange(12,device=DEVICE,dtype=torch.float32)*.2).reshape(6,2)*.03
    velocity=w-n*.2+torch.stack((-n[:,1],n[:,0]),1)*.07
    d=n.new_tensor([-.1,-.025,0.,.025,.04,.06]);spacing=n.new_tensor(.2)
    return velocity,w,d,n,spacing


def oracle(v,near,covered):
    velocity,w,d,n,dx=v;rows=[]
    for i in range(len(d)):
        normal_speed=torch.dot(velocity[i]-w[i],n[i])
        if near[i] and covered[i] and d[i]<dx/4 and normal_speed<0:
            t=torch.minimum(torch.maximum(.5+d[i]/dx,dx.new_tensor(.25)),dx.new_tensor(1.))
            rows.append(-(3-4*t)*normal_speed*n[i])
        else:rows.append(torch.zeros_like(n[i]))
    return torch.stack(rows)


def test_fp32_impulse_independent_primal_reverse_forward():
    initial=values();controls=tuple(v.clone().requires_grad_() for v in initial)
    near=torch.tensor([True,True,True,True,True,True],device=DEVICE)
    covered=torch.tensor([True,True,True,True,False,True],device=DEVICE)
    def evaluate(v):return _normalImpulse(*v[:4],near,covered,v[4])
    directions=tuple(torch.cos(torch.arange(v.numel(),device=DEVICE,dtype=v.dtype)+.3).reshape_as(v)*.03 for v in initial)
    with NoDouble():out=evaluate(controls)
    torch.testing.assert_close(out.double(),oracle(tuple(v.double() for v in initial),near,covered),rtol=4e-6,atol=4e-8)
    load=torch.sin(torch.arange(out.numel(),device=DEVICE,dtype=out.dtype)*.31).reshape_as(out)
    with NoDouble():reverse=torch.autograd.grad(out,controls,load)
    for selected in [*range(len(initial)),None]:
        ds=tuple(d if selected is None or i==selected else torch.zeros_like(d) for i,d in enumerate(directions))
        with torch.autograd.forward_ad.dual_level(),NoDouble():
            primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(tuple(torch.autograd.forward_ad.make_dual(v,d) for v,d in zip(controls,ds))))
        torch.testing.assert_close(primal,out,rtol=0,atol=0)
        torch.testing.assert_close(sum((g.double()*d.double()).sum() for g,d in zip(reverse,ds)),(load.double()*tangent.double()).sum(),rtol=4e-5,atol=4e-6)
        eps=1e-5
        difference=(oracle(tuple(v.double()+eps*d.double() for v,d in zip(initial,ds)),near,covered)-oracle(tuple(v.double()-eps*d.double() for v,d in zip(initial,ds)),near,covered))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)


def test_impulse_face_cap_opening_and_galilean_controls():
    v=torch.tensor([[-.5,.25]],device=DEVICE,dtype=torch.float32);w=v.new_tensor([[.125,.0625]])
    d=v.new_tensor([0.]);n=v.new_tensor([[1.,0.]]);flag=torch.ones(1,device=DEVICE,dtype=torch.bool)
    def run(v,w,d,near=flag,covered=flag):return _normalImpulse(v,w,d,n,near,covered,.25)
    with NoDouble():
        face=run(v,w,d)
        translated=run(v+v.new_tensor([[.5,-.125]]),w+w.new_tensor([[.5,-.125]]),d)
        cap=run(v,w,d-.25)
        opening=run(2*w-v,w,d)
        uncovered=run(v,w,d,covered=~flag)
        far=run(v,w,d+.0625)
    torch.testing.assert_close(face,v.new_tensor([[.625,0.]]),rtol=0,atol=0)
    torch.testing.assert_close(translated,face,rtol=0,atol=0)
    torch.testing.assert_close(cap,2*face,rtol=0,atol=0)
    for value in [opening,uncovered,far]:torch.testing.assert_close(value,torch.zeros_like(value),rtol=0,atol=0)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA impulse replay')
def test_changed_impulse_inputs_and_flags_replay():
    v=list(values());near=torch.ones(6,device=DEVICE,dtype=torch.bool);covered=near.clone()
    def run():return _normalImpulse(*v[:4],near,covered,v[4])
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=run()
    v[0].add_(.03);v[1].sub_(.02);v[2].add_(.005);v[4].mul_(1.1)
    v[3].copy_(v[3].roll(1,0));near[1]=False;covered[3]=False
    graph.replay()
    torch.testing.assert_close(out,run(),rtol=0,atol=0)
    torch.testing.assert_close(out.double(),oracle(tuple(x.double() for x in v),near,covered),rtol=4e-6,atol=4e-8)


@pytest.mark.parametrize('pinned',[False,True])
def test_actual_fp32_box_impulse_route_keeps_all_controls(monkeypatch,pinned):
    from types import SimpleNamespace as NS
    from warpSPHBoundaries.scene import AnalyticBoundary
    from warpSPHBoundaries.scene.scene import Body,BoxRep,Scene
    import warpSPH.modules.analyticBoundary.noPenetration as module
    rep=BoxRep((-.2,-.15),(.2,.15));body=Body(reps=[rep]);provider=AnalyticBoundary(Scene([body],DEVICE),box_mode='polygon')
    monkeypatch.setattr(provider,'compute_dtype',lambda state:torch.float32)
    wall=NS(support=.2,lam=torch.ones(1,2,device=DEVICE,dtype=torch.float32))
    monkeypatch.setattr(module,'evaluateWall',lambda *args,**kwargs:wall)
    monkeypatch.setattr(module,'computeGravity',lambda *args:None)
    monkeypatch.setattr(module,'_wallPinned',lambda provider:[pinned])
    angle=.13;c=torch.cos(torch.tensor(angle));s=torch.sin(torch.tensor(angle))
    local=torch.tensor([[.212,.01],[.218,-.02]])
    points=local@torch.stack((c,-s,s,c)).reshape(2,2).T+torch.tensor([.03,-.02])
    initial=(points.to(DEVICE),torch.tensor([[-.5,-.1],[-.3,.1]],device=DEVICE),
             torch.tensor([.03,-.02],device=DEVICE),torch.tensor(angle,device=DEVICE),
             torch.tensor([.02,.03],device=DEVICE),torch.tensor(.17,device=DEVICE),
             rep.lo.float(),rep.hi.float(),torch.tensor(.2,device=DEVICE))
    def assign(v):
        x,velocity,C,angle,V,w,lo,hi,dx=v
        body.center=C;body.angle=angle;body.linearVelocity=V;body.angularVelocity=w
        rep.lo,rep.hi=lo,hi
        return x,velocity,dx
    def evaluate(v):
        x,velocity,dx=assign(v)
        return module.analyticNoPenShift(provider,NS(positions=x,velocities=velocity),NS(),NS(),dx)
    def reference(v):
        x,velocity,dx=assign(v)
        d,n,covered=provider.scene.signed_distance(x)
        cp=x-d[:,None]*n
        w=torch.zeros_like(cp) if pinned else body.velocityAt(cp)
        return oracle((velocity,w,d,n,dx),torch.ones_like(covered),covered)
    evaluate(initial) # compile/warm before strict auditing
    controls=tuple(v.clone().requires_grad_() for v in initial)
    directions=tuple(torch.cos(torch.arange(v.numel(),device=DEVICE,dtype=v.dtype)+.3).reshape_as(v)*.03 for v in initial)
    with NoDouble():out=evaluate(controls)
    torch.testing.assert_close(out.double(),reference(tuple(v.double() for v in initial)),rtol=4e-6,atol=4e-8)
    load=torch.cos(torch.arange(out.numel(),device=DEVICE,dtype=out.dtype)*.31).reshape_as(out)
    with NoDouble():raw=torch.autograd.grad(out,controls,load,allow_unused=True)
    reverse=tuple(torch.zeros_like(v) if g is None else g for g,v in zip(raw,controls))
    for selected in [*range(len(initial)),None]:
        ds=tuple(d if selected is None or i==selected else torch.zeros_like(d) for i,d in enumerate(directions))
        with torch.autograd.forward_ad.dual_level(),NoDouble():
            primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(tuple(torch.autograd.forward_ad.make_dual(v,d) for v,d in zip(controls,ds))))
        torch.testing.assert_close(primal,out,rtol=0,atol=0)
        torch.testing.assert_close(sum((g.double()*d.double()).sum() for g,d in zip(reverse,ds)),(load.double()*tangent.double()).sum(),rtol=4e-5,atol=4e-6)
        eps=1e-5
        difference=(reference(tuple(v.double()+eps*d.double() for v,d in zip(initial,ds)))-reference(tuple(v.double()-eps*d.double() for v,d in zip(initial,ds))))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)
