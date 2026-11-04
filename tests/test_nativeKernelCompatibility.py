"""Absolute gradient floors and periodic rounding are frontend numerical policy."""
from dataclasses import replace
import pytest
import torch
from warpSPHCore import get_torch_precision,KernelFunctions,SupportScheme
from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
from warpSPH.modules.deltaSPH.wp_viscosityDelta import computeVelocityDiffusionDeltaSPH
from warpSPH.enumTypes import PressureForceScheme
from test_nativeCRKOperators import fixture,force


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('periodic',[False,True])
def test_frontend_near_coincident_gradient_and_periodic_policy(monkeypatch,dim,periodic):
    dtype=get_torch_precision();ctx,e=fixture(dim,dtype)
    q,r=ctx.query,ctx.reference
    q.positions.zero_();r.positions.fill_(.3);r.positions[1].zero_()
    r.positions[1,0]=1e-8 if dtype==torch.float32 else 1e-16
    q.supports.fill_(.001);r.supports.fill_(.001)
    q.densities.fill_(1);r.densities.fill_(1.1);q.masses.fill_(1);r.masses.fill_(1)
    ctx.domain.periodic.fill_(periodic);ctx.adjacency.numNeighbors[1:]=0
    for state in ctx.corrections.crk:
        state.A.fill_(1);state.B.zero_();state.gradA.zero_();state.gradB.zero_()
    for volume in ctx.corrections.volumes:volume.fill_(1)
    for name,value in e.items():
        if isinstance(value,torch.Tensor):
            value.zero_() if 'Velocit' in name else value.fill_(1)
    ctx=replace(ctx,properties=replace(ctx.properties,kernel=KernelFunctions.Wendland2,supportMode=SupportScheme.Gather))
    common=dict(queryParticles=q,referenceParticles=r,operationProperties=ctx.properties,domain=ctx.domain,adjacency=ctx.adjacency)
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        acceleration=force(ctx,e,backend)[0]
        psi=computePsi0Warp(**common)[1]
        pressure=computePressureSurfaceAwareWarp(**common,pressureTerm=PressureForceScheme.nonConservative,
            queryPressures=e['queryPressures'],referencePressures=e['referencePressures'])
        viscosity=computeVelocityDiffusionDeltaSPH(**common,queryVelocities=e['queryVelocities'],referenceVelocities=e['referenceVelocities'],inviscid=True,alpha=.1,c_s=1.)
        results.append((acceleration,psi,pressure,viscosity))
    tolerance=3e-5 if dtype==torch.float32 else 3e-11
    for actual,expected in zip(results[1],results[0]):
        torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance)
        assert torch.isfinite(actual).all()
