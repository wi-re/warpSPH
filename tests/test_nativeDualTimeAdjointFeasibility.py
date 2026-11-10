"""Isolated BDF/gauge feasibility, not a native ACSPH spatial-wrapper port."""
from dataclasses import replace
from types import SimpleNamespace
import os
import torch
from torch.autograd import forward_ad
import warpSPHCore as sph
from warpSPHCore.linalg import AdjointOptions,implicitSolve
from warpSPH.modules.artificialCompressible.dualTime import DualTimeProblem,bdfSource,positionCoordinates

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu');DTYPE=sph.get_torch_precision()


def test_actual_bdf_history_in_coupled_increment_velocity_pressure_residual():
    def tensor(x):return torch.tensor(x,device=DEVICE,dtype=DTYPE,requires_grad=True)
    dt=tensor(.1);body=tensor([.3,-.1]);vprev=tensor([.04,.05]);vprev2=tensor([.03,.04]);step=tensor([.003,.005]);origin=tensor([2.,2.2]);low=tensor([.0001,-.0002]);stiffness=tensor(.2);gauge=tensor(.01)
    parameters=(dt,body,vprev,vprev2,step,origin,low,stiffness,gauge)
    G=tensor([[1.,-1.],[-1.,1.]]).detach();ones=torch.ones(2,device=DEVICE,dtype=DTYPE)
    problem=DualTimeProblem(state=None,config=None,schemeConfig=None,adjacency=None,dtau=.01,k1=None,k2=None,nu=None,bdf=(),history=(),bodyForce=None,wallBodyForce=None,surface=None,contact=None,bounce=None,tableau=None,fluid=None,fluidRows=None,fluidIndex=None,nFluid=2)
    def residual(z,*parameters):
        dt,body,vprev,vprev2,step,origin,low,stiffness,gauge=parameters
        dx,v,p=z[:2],z[2:4],z[4:6]
        current=replace(problem,bdf=(1.5/dt,-2/dt,.5/dt),history=(origin,origin-step,vprev,vprev2),positionOrigin=origin,positionLow=low,previousPositionStep=step)
        bx,bv=bdfSource(current,dx,v)
        world=positionCoordinates(current,dx)
        return torch.cat((v-bx,bv+stiffness*world+G@p-body,G@v+ones*z[6],(p.mean()-gauge).reshape(1)))
    def primal(start,*parameters):
        zero=torch.zeros_like(start);base=residual(zero,*parameters)
        J=torch.stack([residual(v,*parameters)-base for v in torch.eye(7,device=DEVICE,dtype=DTYPE)],1)
        return torch.linalg.solve(J,-base)
    tolerance=2e-5 if DTYPE==torch.float32 else 2e-11
    z,report=implicitSolve(residual,body.new_zeros(7),parameters,primal,options=AdjointOptions(rootAtol=tolerance,rootRtol=0,linearAtol=tolerance*.1,linearRtol=tolerance*.1,maxiter=40,restart=8))
    reference=primal(body.new_zeros(7),*parameters);seed=z.detach().cos()
    actual=torch.autograd.grad(z,parameters,seed);expected=torch.autograd.grad(reference,parameters,seed)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=tolerance,rtol=tolerance)
    direction=tuple(.001*p.detach().cos() for p in parameters)
    with forward_ad.dual_level():
        dual,_=implicitSolve(residual,body.new_zeros(7),tuple(forward_ad.make_dual(p,d) for p,d in zip(parameters,direction)),primal,options=AdjointOptions(rootAtol=tolerance,rootRtol=0,linearAtol=tolerance*.1,linearRtol=tolerance*.1,maxiter=40,restart=8))
        tangent=forward_ad.unpack_dual(dual).tangent
    torch.testing.assert_close(tangent@seed,sum((g*d).sum() for g,d in zip(expected,direction)),atol=tolerance,rtol=tolerance)
    assert abs(float(z[6].detach()))<tolerance # compatible continuity, not artificial multiplier forcing
    assert float(residual(z,*parameters).detach().norm())<=report.rootThreshold
    # A small position-row residual alone cannot certify the coupled root.
    bad=z.detach().clone();bad[4]+=1
    r=residual(bad,*parameters);assert float(r[:2].detach().norm())<tolerance and float(r[2:].detach().norm())>.5
    # Incremental BDF retains a tiny position-step/history contribution even
    # when the same increment rounds away in absolute FP32 coordinates.
    current=replace(problem,bdf=(15.,-20.,5.),history=(origin,origin-step,vprev,vprev2),positionOrigin=origin.detach()*1e6,positionLow=low,previousPositionStep=step)
    small=step.detach()*1e-5
    bx,_=bdfSource(current,small,vprev)
    torch.testing.assert_close(bx,15*small-5*step)
    assert torch.isfinite(bx).all()
