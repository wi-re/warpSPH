"""Surface policy equations, ties, masks, two-pass cover and owned addressing."""
from dataclasses import replace
import math
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.surfaceDetection.wp_barecasco import computeBarecascoSurfaceDetectionWarp as barecasco
from warpSPH.modules.surfaceDetection.wp_barecascoCover import computeBarecascoCoverWarp as cover
from warpSPH.modules.surfaceDetection.wp_barecascoCone import computeBarecascoConeCountWarp as cone
from warpSPH.modules.surfaceDetection.wp_dilate import dilateSurfaceMaskWarp as dilate
from warpSPH.modules.surfaceDetection.wp_maronne import computeMaronneSurfaceDetection as maronne
from warpSPH.modules.surfaceDetection.wp_nearestSurfaceNormal import computeNearestSurfaceNormalWarp as nearest
DTYPE=sph.get_torch_precision()

def args(ctx):
    return dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,adjacency=ctx.adjacency,
        referenceParticles=ctx.reference,crkState=ctx.corrections.crk)

def calls(ctx):
    common=args(ctx);q=ctx.query;r=ctx.reference
    normals=torch.nn.functional.normalize(q.positions-.5,dim=-1);rn=torch.nn.functional.normalize(r.positions-.5,dim=-1)
    mask=(torch.arange(len(q.supports),device=q.positions.device)%3==0).to(q.positions.dtype)
    rm=(torch.arange(len(r.supports),device=r.positions.device)%3==0).to(r.positions.dtype)
    b=barecasco(**common,barecascoThreshold=1.5)
    n=nearest(**common,freeSurfaceMask=mask,normals=normals,referenceFreeSurfaceMask=rm,referenceNormals=rn)
    return (*b,cover(**common),cone(**common,coverAxes=normals,halfAngle=.75),dilate(**common,freeSurfaceMask=rm),maronne(**common,surfaceNormals=normals),*n)

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
@pytest.mark.parametrize('equal',[False,True])
def test_surface_family_warp_parity(monkeypatch,dim,correction,equal):
    ctx,e=fixture(dim,DTYPE,equal=equal);ctx.query.kinds[4:]=1
    ctx=replace(ctx,corrections=sph.Corrections(crk=ctx.corrections.crk[0] if correction else None))
    ctx.adjacency.numNeighbors[1]=0
    out=[]
    for b in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',b);out.append(calls(ctx))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_surface_global_self_and_extras(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(2,DTYPE,equal=True)
    ctx=replace(ctx,corrections=sph.Corrections(),adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=calls(ctx);adj=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for a,b in zip(calls(replace(ctx,adjacency=adj)),expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def test_dense_cover_cone_dilation_and_nearest_winners(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(2,DTYPE,equal=True);ctx=replace(ctx,corrections=sph.Corrections());q=ctx.query;common=args(ctx)
    dx=q.positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1)
    inside=(r<=torch.maximum(q.supports[:,None],q.supports[None,:]));inside.fill_diagonal_(False)
    axis=torch.nn.functional.normalize(q.positions-.5,dim=-1);unit=dx/r.clamp_min(1e-30)[...,None]
    torch.testing.assert_close(cover(**common),(inside[...,None]*unit).sum(1),rtol=3e-5,atol=3e-5)
    expected=(inside&(torch.acos((-(unit*axis[:,None]).sum(-1)).clamp(-1,1))<=.75)).sum(1).to(DTYPE)
    torch.testing.assert_close(cone(**common,coverAxes=axis,halfAngle=.75),expected,rtol=0,atol=0)
    mask=torch.arange(7,device=r.device).remainder(3).eq(0).to(DTYPE)
    # KernelMeanSymmetric has positive weight if either support includes the pair.
    expected_dilate=((r<torch.maximum(q.supports[:,None],q.supports[None,:]))*mask[None]).sum(1)
    torch.testing.assert_close(dilate(**common,freeSurfaceMask=mask),expected_dilate,rtol=0,atol=0)
    distance,normal=nearest(**common,freeSurfaceMask=mask,normals=axis)
    candidate=torch.where((mask>.5)[None] & (r<torch.maximum(q.supports[:,None],q.supports[None,:])),r,1e30)
    minimum,index=candidate.min(1)
    minimum=torch.where(mask>.5,0,minimum);expected_normal=torch.where((mask>.5)[:,None],axis,axis[index])
    torch.testing.assert_close(distance,minimum,rtol=3e-5,atol=3e-5);torch.testing.assert_close(normal,expected_normal,rtol=0,atol=0)
    q.positions.requires_grad_()
    with pytest.raises(NotImplementedError,match='forward-only'):calls(ctx)
