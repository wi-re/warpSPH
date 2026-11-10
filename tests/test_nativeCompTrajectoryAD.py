"""Actual CompSPH integration dependencies and its declared compression contact."""
from dataclasses import replace
import os
import torch
import pytest
from torch.autograd import forward_ad
from warpSPH.runner import CaseSpec
from warpSPH.runner.runner import prepareContext
from warpSPH.cases.compressible.sod import sodCase

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu')


def problem():
    spec=CaseSpec(caseName=sodCase.name,scheme='CompSPH',params=dict(sodCase.params)).merged(**sodCase.defaults).merged(
        device=DEVICE,nx=32,neighborBackend='native',adaptiveDt=False,cudaGraph=False,
        plot=False,video=False,store=False,quiet=True,
        params=dict(sodCase.params,adaptiveSupportScheme='NoScheme',samplingRatio=1))
    ctx=prepareContext(sodCase,spec)
    initial=sodCase.buildSystem(ctx);base=initial.state
    index=torch.arange(len(base.positions),device=DEVICE,dtype=base.positions.dtype)
    dx=2/len(index)
    # Break exact-rest compression contacts without changing the solver's
    # viscosity switches or its selected-branch differential conventions.
    base.positions=base.positions+.012*dx*torch.sin(index*.732)[:,None]
    base.internalEnergies=base.internalEnergies*(1+.01*torch.sin(7*base.positions[:,0]))
    base.velocities=.003*torch.sin(5*base.positions)
    values=tuple(t.detach().clone().requires_grad_() for t in (base.positions,base.masses,base.masses.new_tensor(5/3)))
    def run(values):
        x,mass,gamma=values
        state=base.initializeNewState();state.positions=x;state.masses=mass;state.divergence=torch.zeros_like(mass)
        system=replace(initial,state=state,adjacency=None,pairWork=None,supportGrid=None,listGrid=None)
        scheme=replace(ctx.schemeConfig,gamma=gamma,compPairStorage='expanded')
        for _ in range(3):
            result=ctx.integrator.function(state=system,f=ctx.stepFunction,dt=.0002,config=ctx.config,schemeConfig=scheme)
            assert result.step_status.successful
            system=result.state
        return system.state.velocities,system.state.internalEnergies
    return values,run,dx


def test_actual_compsph_trajectory_position_mass_gamma_products(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    values,run,dx=problem();out=run(values)
    seeds=tuple(torch.cos(torch.arange(t.numel(),device=DEVICE,dtype=t.dtype)*.73).reshape_as(t)/len(t) for t in out)
    bars=torch.autograd.grad(out,values,seeds)
    directions=(dx*torch.sin(torch.arange(values[0].numel(),device=DEVICE,dtype=values[0].dtype)*.83).reshape_as(values[0]),values[1].detach()*.3*torch.cos(torch.arange(len(values[1]),device=DEVICE,dtype=values[1].dtype)*.41),values[2].new_tensor(.1))
    assert all(torch.isfinite(t).all() and bool(t.abs().max()>0) for t in bars)
    with forward_ad.dual_level():
        dual=run(tuple(forward_ad.make_dual(t,d) for t,d in zip(values,directions)))
        tangent=tuple(forward_ad.unpack_dual(t).tangent for t in dual)
    tol=2e-5 if values[0].dtype==torch.float32 else 2e-10
    torch.testing.assert_close(sum((t*s).sum() for t,s in zip(tangent,seeds)),sum((b*d).sum() for b,d in zip(bars,directions)),atol=tol,rtol=tol)
    if values[0].dtype!=torch.float64:
        return
    objective=lambda result:sum((t*s).sum() for t,s in zip(result,seeds))
    for role in range(3):
        observed=[]
        for epsilon in (1e-5,1e-6):
            points=[]
            for sign in (-1,1):
                perturbed=tuple(t.detach()+sign*epsilon*d if k==role else t.detach() for k,(t,d) in enumerate(zip(values,directions)))
                with torch.no_grad():points.append(objective(run(perturbed)))
            observed.append((points[1]-points[0])/(2*epsilon))
        expected=(bars[role]*directions[role]).sum()
        assert min(float((v-expected).abs()) for v in observed)<1e-9+1e-5*float(expected.abs())


def test_zero_relative_velocity_compression_contact_is_one_sided(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    from test_nativeCompForceAD import case
    _,v,_,run=case(1,correction='none',term=3)
    v=list(v);v[8]=torch.zeros_like(v[8]).requires_grad_();v[9]=torch.zeros_like(v[9]).requires_grad_();v=tuple(v)
    params=run.parameters;params.C_l=1;params.C_q=0;params.monaghanSwitch=True
    directions=tuple(torch.cos(torch.arange(t.numel(),device=DEVICE,dtype=t.dtype).reshape_as(t)*.73) if k in (8,9) else None for k,t in enumerate(v))
    # The retained viscosity contribution avoids subtracting pressure to form
    # this independent finite difference. Linear compression-only viscosity is
    # active at ux==0: its declared slope is twice the central kink average.
    result=run(v)[2]
    seed=torch.sin(torch.arange(result.numel(),device=DEVICE,dtype=result.dtype).reshape_as(result))+.3
    gradients=torch.autograd.grad(result,(v[8],v[9]),seed)
    selected=sum((g*d).sum() for g,d in zip(gradients,(directions[8],directions[9])))
    epsilon=1e-3 if result.dtype==torch.float32 else 1e-5
    samples=[]
    for sign in (-1,1):
        with torch.no_grad():samples.append((run(tuple(t if d is None else t+sign*epsilon*d for t,d in zip(v,directions)))[2]*seed).sum())
    central=(samples[1]-samples[0])/(2*epsilon)
    tol=3e-5 if result.dtype==torch.float32 else 2e-10
    torch.testing.assert_close(selected,2*central,atol=tol,rtol=tol)
