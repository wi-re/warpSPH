"""Liu ghost moments and vector no-penetration response, wide/owned field roles."""
from dataclasses import replace
import math
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.liu.wp_mat import computeLiuMatricesWarp
from warpSPH.modules.mdbc.wp_nopenshift import computeMdbcNoPenShiftWarp
DTYPE=sph.get_torch_precision()


def test_ghost_interpolation_borrows_noncontiguous_physical_rows(monkeypatch):
    from warpSPH.modules.mdbc._ghostAdjacency import ghostAdjacency
    ctx,e=fixture(2,DTYPE,equal=True);r=ctx.query
    rows=torch.tensor([5,2,6],device=r.positions.device)
    r.kinds[:]=torch.tensor([0,1,2,0,1,2,2],device=r.positions.device)
    original=replace(ctx.adjacency,hashMap=None)
    selected=ghostAdjacency(original,rows)
    assert selected.paddedJ.data_ptr()==original.paddedJ.data_ptr()
    assert selected.paddedI is None and selected.numRows==len(rows)
    assert torch.equal(selected.edgeOffsets,original.edgeOffsets[rows])
    props=replace(ctx.properties,supportMode=sph.SupportScheme.Scatter,
                  operationMode=sph.OperationDirection.FluidToGhost)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    result=computeLiuMatricesWarp(r.positions[rows],r,r.densities,props,ctx.domain,adjacency=selected)
    dx=r.positions[rows,None]-r.positions[None]
    dx=torch.remainder(dx+.5,1)-.5
    count=((dx.norm(dim=-1)<r.supports[None])&(r.kinds==0)[None]).sum(1).int()
    torch.testing.assert_close(result[-1],count,rtol=0,atol=0)


def test_liu_observation_queries_retain_reference_mass_derivatives(monkeypatch):
    ctx,e=fixture(2,DTYPE,equal=True);r=ctx.query
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    r.masses.requires_grad_()
    result=computeLiuMatricesWarp(r.positions,r,r.densities,ctx.properties,ctx.domain,adjacency=ctx.adjacency)
    bar=torch.autograd.grad(sum(x.sum() for x in result[:3]),r.masses)[0]
    assert bar.isfinite().all()

def calls(ctx,e):
    q=ctx.query;r=ctx.reference;c=ctx.corrections
    common=dict(operationProperties=ctx.properties,domain=ctx.domain,adjacency=ctx.adjacency,queryVolumes=c.volumes[0],referenceVolumes=c.volumes[1],crkState=c.crk,renormalizationState=c.renorm)
    # Liu positions are independent of the particle/correction query prefix.
    liu=computeLiuMatricesWarp(queryPositions=(q.positions+.03).contiguous(),referenceParticles=r,referenceQuantities=e['referencePressures'],**common)
    mdbc=computeMdbcNoPenShiftWarp(spacing=0.5,queryParticles=q,referenceParticles=r,queryVelocities=e['queryVelocities'],referenceVelocities=e['referenceVelocities'],queryOffsets=q.positions*.1,referenceOffsets=(r.positions-.5)*.1,**common)
    return *liu,*mdbc

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('correction',[False,True])
def test_boundary_family_warp_parity(monkeypatch,dim,correction):
    ctx,e=fixture(dim,DTYPE,equal=True);ctx.query.kinds[4:]=1;ctx.adjacency.numNeighbors[1]=0
    c=ctx.corrections;ctx=replace(ctx,corrections=sph.Corrections(volumes=c.volumes,crk=c.crk[0] if correction else None,renorm=torch.eye(dim,device=ctx.query.positions.device,dtype=DTYPE).repeat(7,1,1)*1.1 if correction else None))
    out=[]
    for b in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',b);out.append(calls(ctx,e))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)

@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_boundary_field_roles(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(2,DTYPE,equal=True);ctx=replace(ctx,corrections=sph.Corrections(crk=ctx.corrections.crk[0],volumes=ctx.corrections.volumes),adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=calls(ctx,e);adj=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for a,b in zip(calls(replace(ctx,adjacency=adj),e),expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def test_dense_liu_system_and_tilted_reflection_equations(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=fixture(2,DTYPE,equal=True);ctx=replace(ctx,corrections=sph.Corrections());q=ctx.query;positions=(q.positions+.03).contiguous()
    dx=positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1);h=q.supports[None];z=r/h
    w=7/math.pi*(1-z).clamp_min(0)**4*(1+4*z)/h**2
    gradient=(-140/math.pi*(1-z).clamp_min(0)**3/h**4)[...,None]*dx;V=q.masses/q.densities
    wv=w*V[None];gv=gradient*V[None,:,None];Q=e['referencePressures']
    expected_vec=torch.cat(((wv*Q[None]).sum(1)[:,None],(gv*Q[None,:,None]).sum(1)),1)
    matrix=q.positions.new_zeros(7,3,3);matrix[:,0,0]=wv.sum(1);matrix[:,0,1:]=-(wv[...,None]*dx).sum(1);matrix[:,1:,0]=gv.sum(1);matrix[:,1:,1:]=-(V[None,:,None,None]*dx[...,None]*gradient[...,None,:]).sum(1)
    out=calls(ctx,e)
    for a,b in zip(out[:3],(wv.sum(1),expected_vec,matrix)):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    # Independent no-penetration sum, including tilted normals and signed gap.
    dx=q.positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1);off=(q.positions-.5)*.1
    length=off.norm(dim=-1)+1e-12;normal=-off/length[:,None];gap=(dx*normal[None]).sum(-1);vn=((e['queryVelocities'][:,None]-e['queryVelocities'][None])*normal[None]).sum(-1);spacing=q.masses.sqrt()
    active=(r<1.25*spacing[:,None])&(gap<.75*length[None])&(length[None]<1.75*spacing[:,None])&(vn<0)
    factor=3-4*(gap/(length[None]+1e-12)).clamp(.25,1);expected=(-factor[...,None]*vn[...,None]*normal[None]*active[...,None]).sum(1)
    expected=expected/(active.sum(1).to(DTYPE)[:,None]+1e-12)
    torch.testing.assert_close(out[4],expected,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    torch.testing.assert_close(out[5],active.sum(1).int()[:,None].expand(-1,2),rtol=0,atol=0)
    q.positions.requires_grad_()
    result=calls(ctx,e)
    bar=torch.autograd.grad(sum(x.sum() for x in (*result[:3],result[4])),q.positions)[0]
    assert bar.isfinite().all()


@pytest.mark.parametrize('widths',[(torch.int32,torch.int64),(torch.int64,torch.int32)])
def test_partial_liu_queries_keep_reference_correction_prefix_and_wide_csr(monkeypatch,widths):
    ctx,e=fixture(2,DTYPE);r=ctx.reference;positions=(ctx.query.positions[:3]+.03).contiguous()
    out=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        if backend=='native':
            ctx.adjacency.paddedJ=ctx.adjacency.paddedJ.to(widths[0]);ctx.adjacency.edgeOffsets=ctx.adjacency.edgeOffsets.to(widths[1])
        out.append(computeLiuMatricesWarp(positions,r,e['referencePressures'],ctx.properties,ctx.domain,
            adjacency=ctx.adjacency,crkState=ctx.corrections.crk[0],referenceVolumes=ctx.corrections.volumes[1]))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


@pytest.mark.parametrize('direction', [sph.OperationDirection.FluidToGhost,
                                      sph.OperationDirection.BoundaryToGhost,
                                      sph.OperationDirection.AllToAll])
def test_liu_observation_queries_filter_only_reference_kinds(monkeypatch,direction):
    ctx,e=fixture(2,DTYPE);r=ctx.reference
    r.kinds[:]=torch.tensor([1,1,1,0,1,2,0,1,2,0,1],device=r.kinds.device)
    # Observation points are compacted independently of the physical prefix.
    # In particular, the first three physical particles are not ghost queries.
    positions=(r.positions[[8,5,2]]+.03).contiguous()
    props=replace(ctx.properties,operationMode=direction,supportMode=sph.SupportScheme.Scatter)
    allowed=(r.kinds==0 if direction is sph.OperationDirection.FluidToGhost else
             r.kinds==1 if direction is sph.OperationDirection.BoundaryToGhost else r.kinds!=2)
    delta=positions[:,None]-r.positions[None]
    delta=torch.remainder(delta+.5,1)-.5
    expected_count=((delta.norm(dim=-1)<r.supports[None])&allowed[None]).sum(1).int()
    assert bool((expected_count>0).all())
    results=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        adjacency=ctx.adjacency
        if backend=='native':
            adjacency=replace(adjacency,paddedJ=adjacency.paddedJ.long(),
                              edgeOffsets=adjacency.edgeOffsets.long())
        def evaluate(reference,values):
            return computeLiuMatricesWarp(positions,reference,values,props,ctx.domain,
                                          adjacency=adjacency)
        baseline=evaluate(r,e['referencePressures'])
        torch.testing.assert_close(baseline[3],expected_count,rtol=0,atol=0)
        poisoned=replace(r,masses=torch.where(allowed,r.masses,r.masses*1e6),
                         densities=torch.where(allowed,r.densities,r.densities*.17))
        values=torch.where(allowed,e['referencePressures'],e['referencePressures']*1e7+123456.)
        for before,after in zip(baseline,evaluate(poisoned,values)):
            torch.testing.assert_close(after,before,rtol=0,atol=0)
        forbidden=evaluate(r,(~allowed).to(DTYPE))
        assert torch.count_nonzero(forbidden[1])==0
        results.append(baseline)
    tolerance=3e-5 if DTYPE==torch.float32 else 3e-11
    for left,right in zip(*results):
        torch.testing.assert_close(right,left,rtol=tolerance,atol=tolerance)
