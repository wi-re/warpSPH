"""Delta family parity with all physical branches and correction combinations."""
from dataclasses import replace
import pytest
import torch
from warpSPHCore import get_torch_precision, SupportScheme, KernelFunctions, OperationDirection
from warpSPH.enumTypes import DensityDiffusionScheme, PressureForceScheme
from warpSPH.modules.deltaSPH.wp_densityDelta import computeDensityDiffusionDeltaSPH
from warpSPH.modules.deltaSPH.wp_viscosityDelta import computeVelocityDiffusionDeltaSPH
from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
from test_nativeCRKOperators import fixture


def inputs(dim,variant):
    ctx,e=fixture(dim,get_torch_precision())
    correction=ctx.corrections
    correction=replace(correction,crk=correction.crk if variant%2 else None)
    if variant%3==1:
        eye=torch.eye(dim,device=ctx.query.positions.device,dtype=ctx.query.positions.dtype)
        correction=replace(correction,renorm=(eye+.03*torch.ones_like(eye)).expand(7,-1,-1).contiguous())
    properties=replace(ctx.properties,supportMode=list(SupportScheme)[variant%len(SupportScheme)],
        kernel=[KernelFunctions.Wendland2,KernelFunctions.Wendland4,KernelFunctions.B7][variant%3],
        operationMode=OperationDirection.FluidToFluid)
    ctx.query.kinds[2]=1;ctx.reference.kinds[3]=1
    ctx.adjacency.numNeighbors[4]=0
    ctx=replace(ctx,properties=properties,corrections=correction)
    common=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,
        queryVolumes=correction.volumes[0],referenceVolumes=correction.volumes[1],adjacency=ctx.adjacency,
        referenceParticles=ctx.reference,crkState=correction.crk,renormalizationState=correction.renorm)
    return ctx,e,common


def paired(monkeypatch,call):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp');expected=call()
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');actual=call()
    tol=3e-5 if actual.dtype==torch.float32 else 3e-11
    torch.testing.assert_close(actual,expected,rtol=tol,atol=tol)
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[2])==0 and torch.count_nonzero(actual[4])==0


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('scheme',list(DensityDiffusionScheme))
def test_all_density_schemes_and_fields(monkeypatch,dim,scheme):
    ctx,e,common=inputs(dim,scheme.value)
    values=dict(queryGradRho=e['queryVelocities'],referenceGradRho=e['referenceVelocities'],
        queryGradRhoL=e['queryVelocities']*.7,referenceGradRhoL=e['referenceVelocities']*.7,
        rho0=1.3,c0=2.1,gravity=ctx.query.positions.new_full((dim,),-.5))
    if scheme.value%2:
        values.update(queryField=e['queryEnergies'],referenceField=e['referenceEnergies'])
    paired(monkeypatch,lambda:computeDensityDiffusionDeltaSPH(**common,densityScheme=scheme,**values))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('variant',range(4))
def test_velocity_branches_and_corrections(monkeypatch,dim,variant):
    ctx,e,common=inputs(dim,variant)
    paired(monkeypatch,lambda:computeVelocityDiffusionDeltaSPH(**common,inviscid=variant==0,
        approachOnly=variant!=1,morris=variant==3,alpha=.09,c_s=2.2,nu=.013,
        queryVelocities=e['queryVelocities'],referenceVelocities=e['referenceVelocities']))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('scheme',list(PressureForceScheme))
def test_pressure_signs_broadcast_masks_and_corrections(monkeypatch,dim,scheme):
    ctx,e,common=inputs(dim,scheme.value)
    qP=e['queryPressures']-.7;rP=e['referencePressures']-.7
    if scheme.value==1:qP=qP[:1];rP=rP[:1]
    mask=ctx.query.kinds.clone();mask[0]=1
    paired(monkeypatch,lambda:computePressureSurfaceAwareWarp(**common,pressureTerm=scheme,
        queryPressures=qP,referencePressures=rP,querySurfaceMask=mask,
        referenceSurfaceMask=ctx.reference.kinds))


def test_explicit_native_density_accepts_derivatives(monkeypatch):
    ctx,e,common=inputs(2,2)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    ctx.query.densities.requires_grad_()
    y=computeDensityDiffusionDeltaSPH(**common,densityScheme=DensityDiffusionScheme.densityOnly)
    g,=torch.autograd.grad(y.sum(),ctx.query.densities)
    assert g.isfinite().all() and g.count_nonzero()


@pytest.mark.parametrize('mode',[0,1])
def test_reference_mass_metadata(monkeypatch,mode):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e,common=inputs(2,2)
    for bad in (ctx.reference.masses[:-1],ctx.reference.masses.to(torch.int32)):
        ref=replace(ctx.reference,masses=bad);args={**common,'referenceParticles':ref}
        with pytest.raises(RuntimeError,match='reference masses'):
            if mode==0:computeDensityDiffusionDeltaSPH(**args,densityScheme=DensityDiffusionScheme.densityOnly)
            else:computeVelocityDiffusionDeltaSPH(**args,queryVelocities=e['queryVelocities'],referenceVelocities=e['referenceVelocities'])
