"""Pressure diagonal and periodic wall moment: corrections, masks and owned rows."""
from dataclasses import replace
import math, os
import pytest, torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.incompressible.wp_alpha import computeAlphaWarp
from warpSPH.modules.incompressible.wp_wallMoment import computeWallMomentWarp

DTYPE=sph.get_torch_precision()

def calls(ctx):
    c=ctx.corrections
    common=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,
        adjacency=ctx.adjacency,referenceParticles=ctx.reference,
        queryVolumes=c.volumes[0],referenceVolumes=c.volumes[1],crkState=c.crk,renormalizationState=c.renorm)
    alpha=computeAlphaWarp(**common,queryApparentAreas=ctx.query.masses/ctx.query.densities,
        referenceApparentAreas=ctx.reference.masses/ctx.reference.densities)
    return alpha,computeWallMomentWarp(**common)

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('corrections',[False,True])
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.Wendland4,sph.KernelFunctions.B7])
def test_pressure_and_wall_parity(monkeypatch,dim,corrections,kernel):
    ctx,e=fixture(dim,DTYPE,equal=True);q=ctx.query;q.kinds[4:]=1
    # The frontend API accepts a query correction, not a pair.
    c=ctx.corrections
    ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel,operationMode=sph.OperationDirection.FluidToBoundary),
        corrections=sph.Corrections(volumes=c.volumes,crk=c.crk[0] if corrections else None,
        renorm=torch.eye(dim,device=q.positions.device,dtype=DTYPE).repeat(7,1,1)*1.1 if corrections else None))
    ctx.adjacency.numNeighbors[1]=0
    out=[]
    for b in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',b);out.append(calls(ctx))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('dim',[1,2,3])
def test_dense_periodic_moment_and_diagonal(monkeypatch,dim):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(dim,DTYPE,equal=True)
    ctx=replace(ctx,corrections=sph.Corrections());q=ctx.query;q.kinds[4:]=1
    dx=q.positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1)
    power=3 if dim==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[dim-1]
    hq=q.supports[:,None];hr=q.supports[None,:]
    def radial(h):return -C*power*(power+1)*(1-r/h).clamp_min(0)**(power-1)/h**(dim+2)
    def kernel(h):return C*(1-r/h).clamp_min(0)**power*(1+power*r/h)/h**dim
    grad=(.5*(radial(hq)+radial(hr)))[...,None]*dx;w=.5*(kernel(hq)+kernel(hr));V=q.masses/q.densities
    A=(V[None,:,None]*grad).sum(1)
    B=(V[None,:]**2/q.masses[None,:]*(q.kinds==0)[None,:]*grad.square().sum(-1)).sum(1)
    expected_alpha=V/q.masses*A.square().sum(-1)+V*B
    expected_moment=(q.masses[None,:,None]*w[...,None]*dx).sum(1)
    for a,b in zip(calls(ctx),(expected_alpha,expected_moment)):
        torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_global_roles(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(2,DTYPE,equal=True)
    ctx=replace(ctx,corrections=sph.Corrections(volumes=ctx.corrections.volumes,crk=ctx.corrections.crk[0]),
        adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=calls(ctx)
    adj=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for a,b in zip(calls(replace(ctx,adjacency=adj)),expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_widths_and_guards(monkeypatch,widths):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(2,torch.float64,equal=True,widths=widths)
    ctx=replace(ctx,corrections=sph.Corrections());expected=calls(ctx);adj=ctx.adjacency
    adj.paddedJ=torch.cat((adj.paddedJ.new_full((5,),-1),adj.paddedJ));adj.edgeOffsets+=5
    for a,b in zip(calls(ctx),expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    with pytest.raises(NotImplementedError,match='per-cell'):
        calls(replace(ctx,adjacency=None))
    ctx.query.positions.requires_grad_()
    gradient,=torch.autograd.grad(sum(x.sum() for x in calls(ctx)),ctx.query.positions)
    assert gradient.isfinite().all() and gradient.count_nonzero()
