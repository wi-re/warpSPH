"""Complete generic and named-reference ACSPH families with frozen input roles."""
from dataclasses import replace
from types import SimpleNamespace
import math
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.artificialCompressible.wp_jstSwitch import computeJstSwitchWarp
from warpSPH.modules.artificialCompressible.wp_residual import fusedPairSums
from warpSPH.modules.artificialCompressible import dyngpusphOperators as dyn
from warpSPH.modules.artificialCompressible.dyngpusphShifting import reference_surface,shift_and_remap
DTYPE=sph.get_torch_precision()

def prepare(dim):
    ctx,e=fixture(dim,DTYPE,equal=True);ctx=replace(ctx,corrections=sph.Corrections());q=ctx.query
    q.kinds[5]=1;q.kinds[6]=2;q.velocities=e['queryVelocities'];q.pressures=e['queryPressures']-.4
    q.surfaceIndicators=torch.arange(7,device=q.positions.device,dtype=torch.int32).remainder(3)
    cfg=SimpleNamespace(kernel=ctx.properties.kernel,domain=ctx.domain,verletScale=1.,dx=.2,dim=dim)
    return ctx,e,cfg

def generic(ctx,e,cfg,term):
    q=ctx.query;scheme=SimpleNamespace(pressureForceTerm=term)
    jst=computeJstSwitchWarp(q,ctx.properties,ctx.domain,q.pressures,adjacency=ctx.adjacency)
    fused=fusedPairSums(q,cfg,scheme,ctx.adjacency,.013,e['referenceVelocities']*.7,q.densities*.1)
    return jst,*fused

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('term',list(PressureForceScheme))
def test_generic_pressure_policies_warp_parity(monkeypatch,dim,term):
    ctx,e,cfg=prepare(dim);ctx.adjacency.numNeighbors[1]=0;out=[]
    for b in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',b);out.append(generic(ctx,e,cfg,term))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def reference(ctx,e,cfg,cells=False):
    q=ctx.query;n=len(q.supports);axis=torch.nn.functional.normalize(q.positions-.5,dim=-1)
    lam=torch.linspace(.1,1.,n,device=q.positions.device,dtype=DTYPE);edge=q.surfaceIndicators.to(DTYPE)
    kw=dict(cell_positions=q.positions if cells else None)
    c=dyn.closures(q,cfg,ctx.adjacency,lam,edge,e['queryVelocities']*.1,**kw)
    m=dyn.moments(q,cfg,ctx.adjacency,**kw)
    r=dyn.residual_terms(q,cfg,ctx.adjacency,c[1],c[2],c[3],c[4],m[2],m[3],edge,**kw)
    frozen=dyn.residual_terms(q,cfg,ctx.adjacency,c[1],c[2],c[3],c[4],m[2],m[3],edge,frozen_switch=lam,**kw)
    raw=dyn.raw_surface(q,cfg,ctx.adjacency,lam,axis)
    surf=reference_surface(q,q,cfg,stage_adjacency=ctx.adjacency,accepted_adjacency=ctx.adjacency)
    shift=shift_and_remap(q,cfg,dt=.001,lambdas=lam,edges=edge,normals=axis,pair_multiplicity=3,**kw)
    return *c,*m,*r,*frozen,raw,*surf,*shift

@pytest.mark.parametrize('cells',[False,True])
def test_all_reference_closures_surface_residual_and_transport(monkeypatch,cells):
    ctx,e,cfg=prepare(2);ctx=replace(ctx,domain=replace(ctx.domain,periodic=torch.zeros_like(ctx.domain.periodic)));cfg.domain=ctx.domain
    out=[]
    for b in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',b);out.append(reference(ctx,e,cfg,cells))
    for k,(a,b) in enumerate(zip(*out)):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11,msg=lambda msg:f'channel {k}: {msg}')

@pytest.mark.parametrize('chunks',[1,2,4])
def test_generic_and_reference_owned_global_roles(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e,cfg=prepare(2)
    ctx=replace(ctx,domain=replace(ctx.domain,periodic=torch.zeros_like(ctx.domain.periodic)));cfg.domain=ctx.domain
    ctx=replace(ctx,adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=(*generic(ctx,e,cfg,PressureForceScheme.Antuono),*reference(ctx,e,cfg))
    adj=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    actual=(*generic(replace(ctx,adjacency=adj),e,cfg,PressureForceScheme.Antuono),*reference(replace(ctx,adjacency=adj),e,cfg))
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def test_independent_jst_average_and_derivative_guard(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e,cfg=prepare(2);q=ctx.query
    dx=q.positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1)
    def w(h):z=r/h;return 7/math.pi*(1-z).clamp_min(0)**4*(1+4*z)/h**2
    weight=.5*(w(q.supports[:,None])+w(q.supports[None]))*(q.masses/q.densities)[None]*(q.kinds!=2)[None]
    ratio=(q.pressures[:,None]-q.pressures[None]).abs()/(q.pressures[:,None]+q.pressures[None]).abs().clamp_min(1e-8)
    expected=(ratio*weight).sum(1)/weight.sum(1).clamp_min(1e-8)
    torch.testing.assert_close(generic(ctx,e,cfg,PressureForceScheme.i)[0],expected,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    q.positions.requires_grad_()
    with pytest.raises(NotImplementedError,match='forward-only'):generic(ctx,e,cfg,PressureForceScheme.i)
