"""Positive-kernel counts/sums and bounded distribution/limiter diagnostics."""
from dataclasses import replace
from types import SimpleNamespace
import math
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.util.wp_numNeighbors import countNeighborsWarp
from warpSPH.modules.util.wp_sum import warpSum
from warpSPH.modules.diagnostics.distribution import distributionRows
from warpSPH.modules.util.native.nt_util import mean_phi
from warpSPH.modules.reconstruction.diagnostics import computePairPhiMean
from warpSPH.configurations.moduleConfigurations.diffusionParameters import DiffusionParameters
DTYPE=sph.get_torch_precision()

def calls(ctx,values):
    c=ctx.corrections;common=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,
        adjacency=ctx.adjacency,referenceParticles=ctx.reference,crkState=c.crk)
    return countNeighborsWarp(**common),warpSum(**common,queryValues=values)

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('rank',[0,1,2])
@pytest.mark.parametrize('crk',[False,True])
def test_utility_warp_parity_and_rank(monkeypatch,dim,rank,crk):
    ctx,e=fixture(dim,DTYPE);ctx.query.kinds[4:]=1;ctx.reference.kinds[6:]=1;ctx.adjacency.numNeighbors[1]=0
    ctx=replace(ctx,corrections=sph.Corrections(crk=ctx.corrections.crk[0] if crk else None),properties=replace(ctx.properties,operationMode=sph.OperationDirection.BoundaryToFluid))
    values=torch.arange(len(ctx.reference.supports)*dim**rank,device=ctx.query.positions.device,dtype=DTYPE).reshape(len(ctx.reference.supports),*([dim]*rank))*.1
    out=[]
    for b in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',b);out.append(calls(ctx,values))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_roles_and_distribution_equation(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(2,DTYPE,equal=True);ctx.query.kinds[4:]=1
    ctx=replace(ctx,corrections=sph.Corrections(),adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain);q=ctx.query;values=e['queryVelocities'];expected=(*calls(ctx,values),*distributionRows(q,cfg,ctx.adjacency))
    adj=buildChunkedVerletList(q,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    actual=(*calls(replace(ctx,adjacency=adj),values),*distributionRows(q,cfg,adj))
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    dx=q.positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1)
    active=(q.kinds==0)[:,None]&(q.kinds==0)[None];active.fill_diagonal_(False)
    expected_min=torch.where(active,r,float('inf')).min(1).values;expected_count=active.sum(1).to(DTYPE)
    torch.testing.assert_close(actual[2],expected_min,rtol=3e-5,atol=3e-5);torch.testing.assert_close(actual[3],expected_count,rtol=0,atol=0)

@pytest.mark.parametrize('policy',[1,2,3,4])
def test_mean_phi_reuses_pair_limiter_and_bounded_owned_rows(monkeypatch,policy):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    import warpSPH.modules.reconstruction.diagnostics as diagnostics
    ctx,e=fixture(2,DTYPE,equal=True);ctx=replace(ctx,corrections=sph.Corrections());q=ctx.query
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain);p=DiffusionParameters();p.velocityPairPolicy=policy;p.reconstructionEtaCrit=.2;p.reconstructionEtaFold=.1
    q.velocities=e['queryVelocities'];grad=e['queryVelocityTensor'];b=q.supports*.1
    monkeypatch.setattr(diagnostics,'reconstructionInputs',lambda *args:(p,grad,b))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp');expected=computePairPhiMean(SimpleNamespace(state=q,adjacency=ctx.adjacency),cfg,p)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');actual=mean_phi(q,cfg,p,ctx.adjacency,grad,b)
    torch.testing.assert_close(actual,expected,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    adj=buildChunkedVerletList(q,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=2),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    torch.testing.assert_close(mean_phi(q,cfg,p,adj,grad,b),actual,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
