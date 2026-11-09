"""Current ACSPH primal controls, scalar order and stable candidate traversal."""
from dataclasses import replace
from types import SimpleNamespace
import os
import pytest
import torch
import warp as wp
from warpSPHCore import AdjacencyList,get_torch_precision
from warpSPH.modules.artificialCompressible.referenceExecution import arithmetic
from warpSPH.modules.artificialCompressible.referenceExecution.cone import raw_surface
from warpSPH.modules.artificialCompressible.referenceExecution.traversal import StageTraversal
from test_nativeArtificialCompressibleOperators import prepare
from warpSPH.modules.artificialCompressible import dyngpusphOperators as dyn
from warpSPH.modules.artificialCompressible import dyngpusphShifting as shift


DEVICE=os.environ.get("WARPSPH_TEST_DEVICE","cpu")

def no_warp(*args,**kwargs):
    raise AssertionError('native ACSPH dispatched a Warp kernel')


@pytest.mark.skipif(DEVICE!='cuda',reason='CUDA contraction-order regression')
def test_native_pair_gradient_preserves_warp_squared_distance_rounding(monkeypatch):
    if get_torch_precision()!=torch.float32:
        pytest.skip('FP32 cancellation regression')
    ctx,_,cfg=prepare(2);q=ctx.query
    cfg.domain=replace(cfg.domain,periodic=torch.zeros_like(cfg.domain.periodic))
    q.kinds.fill_(2);q.kinds[:2]=0
    q.masses.fill_(.0001);q.densities.fill_(1)
    q.supports.fill_(0.039997588843107224)
    q.positions.zero_();q.pressures.zero_();q.pressures[1]=1
    # One neighbor exposes the pair gradient directly, without a matrix inverse.
    # These nearly symmetric displacements distinguish the two FMA orders.
    for sx,sy in [(1,1),(-1,1),(1,-1),(-1,-1)]:
        q.positions[1]=q.positions.new_tensor([-sx*0.029996395111083984,-sy*0.009999997913837433])
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp')
        expected=dyn.moments(q,cfg,ctx.adjacency,stable_distance=True)[2][0]
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
        actual=dyn.moments(q,cfg,ctx.adjacency,stable_distance=True)[2][0]
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_native_scratch_indices_are_lossless_with_a_wide_reference_fallback():
    from warpSPH.modules.artificialCompressible.native.nt_runtime import compact_indices
    ids=torch.tensor([2,0,2,-1],dtype=torch.int64)
    counts=torch.tensor([3],dtype=torch.int32);offsets=torch.tensor([0],dtype=torch.int64)
    candidate=AdjacencyList(None,ids,counts,offsets,1,3,numEdges=3)
    narrow=compact_indices(candidate)
    assert narrow.paddedJ.dtype==torch.int32 and torch.equal(narrow.paddedJ.long(),ids)
    assert narrow.edgeOffsets is offsets and narrow.numNeighbors is counts
    wide=replace(candidate,numCols=2**31+1,paddedJ=torch.tensor([2**31],dtype=torch.int64))
    assert compact_indices(wide) is wide


@pytest.mark.parametrize('mode',range(5))
def test_native_bdf_rk_order_and_forward_only(monkeypatch,mode):
    dtype=get_torch_precision()
    generator=torch.Generator(device=DEVICE).manual_seed(741)
    a,b,c,d=[torch.randn((37,2),generator=generator,dtype=dtype,device=DEVICE) for _ in range(4)]
    kernels=[arithmetic._rk,arithmetic._bdf,arithmetic._bdf_differences,arithmetic._bdf_increment,arithmetic._rk_three]
    inputs=[[a,b,.13],[a,b,c,1.3,-2.7,.9],[a,b,c,1.3,.9],[a,b,1.3,.9],[a,b,c,d,.13,.27,.09]]
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','warp')
    expected=arithmetic.launch(kernels[mode],inputs[mode],torch.empty_like(a))
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');monkeypatch.setattr(wp,'launch',no_warp)
    actual=arithmetic.launch(kernels[mode],inputs[mode],torch.empty_like(a))
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    a.requires_grad_()
    with pytest.raises(NotImplementedError,match='forward-only'):
        arithmetic.launch(kernels[mode],inputs[mode],torch.empty_like(a))


@pytest.mark.parametrize('wide',[False,True])
@pytest.mark.parametrize('source_cells',[False,True])
def test_native_selection_keeps_order_duplicates_and_updated_coordinates(monkeypatch,wide,source_cells):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');monkeypatch.setattr(wp,'launch',no_warp)
    dtype=get_torch_precision();index=torch.int64 if wide else torch.int32
    positions=torch.tensor([[-.0499,-.0499],[-.0471,-.0499],[-.0501,-.0499],[-.0438,-.0499],[-.0499,-.0471],[-.0499,-.0468],[-.0499,-.0499]],dtype=dtype)
    cells=positions.clone();cells[3,0]=-.040
    kinds=torch.tensor([0,0,1,0,0,0,2],dtype=torch.int32);supports=torch.full((7,),.003,dtype=dtype)
    counts=torch.tensor([0,1,31,32,33,64,65],dtype=torch.int32)
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)[:-1])).to(index)
    neighbors=((torch.arange(int(counts.sum()))*5+2)%7).to(index)
    positions,cells,kinds,supports,counts,offsets,neighbors=[v.to(DEVICE) for v in (positions,cells,kinds,supports,counts,offsets,neighbors)]
    candidate=AdjacencyList(None,neighbors,counts,offsets,7,7,numEdges=len(neighbors));traversal=StageTraversal(candidate,narrow_indices=not wide)
    for motion in [0.,.001,-.001,.003,0.]:
        positions[0,0]=-.0499+motion
        out=traversal.select(positions,supports,kinds,cells,source_cells=source_cells)
        for i in range(7):
            expected=[]
            for j in neighbors[int(offsets[i]):int(offsets[i])+int(counts[i])].tolist():
                if i==j or kinds[j]==2:continue
                if source_cells:
                    ci=torch.floor((positions[i]+.05)/supports[i]).to(torch.int64)
                    cj=torch.floor((cells[j]+.05)/supports[i]).to(torch.int64)
                    dx,dy=((cj-ci)&torch.tensor([1023,511],device=DEVICE)).tolist()
                    if not ((dx<=1 or dx>=1023) and (dy<=1 or dy>=511)):continue
                if bool(((positions[i]-positions[j]).square().sum()>=supports[i].square())):continue
                expected.append(j)
            at=int(offsets[i]);n=int(out.numNeighbors[i])
            assert out.paddedJ[at:at+n].tolist()==expected


@pytest.mark.parametrize('source_cells',[False,True])
@pytest.mark.parametrize('normalized',[False,True])
def test_native_frozen_cone_and_current_shift_policies(monkeypatch,source_cells,normalized):
    ctx,e,cfg=prepare(2);q=ctx.query
    ctx=replace(ctx,domain=replace(ctx.domain,periodic=torch.zeros_like(ctx.domain.periodic)));cfg.domain=ctx.domain
    n=len(q.positions);dtype=q.positions.dtype
    normals=torch.nn.functional.normalize(q.positions-.5,dim=-1)
    # Missing normals and frozen cells exercise source/validated angle branches.
    normals[0]=0;cells=q.positions.clone();cells[1]+=.4
    lam=torch.linspace(.1,1.,n,dtype=dtype,device=DEVICE);edge=torch.arange(n,dtype=dtype,device=DEVICE).remainder(3)
    kwargs=dict(cell_positions=cells if source_cells else None,stable_distance=True)
    results=[]
    for backend in ['warp','native']:
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend)
        c=dyn.closures(q,cfg,ctx.adjacency,lam,edge,e['queryVelocities']*.1,**kwargs)
        m=dyn.moments(q,cfg,ctx.adjacency,**kwargs)
        r=dyn.residual_terms(q,cfg,ctx.adjacency,c[1],c[2],c[3],c[4],m[2],m[3],edge,**kwargs)
        cone=raw_surface(q,cfg,ctx.adjacency,lam,normals,cell_positions=cells,source_cells=source_cells,normalized_angles=normalized,stable_distance=True)
        shifts=[]
        for multiplicity,remap,clamp,cohesion,regularization in [(1,1,False,True,True),(3,1,True,True,True),(1,3,False,False,True),(1,1,True,True,False)]:
            shifts.extend(shift.shift_and_remap(q,cfg,dt=.001,lambdas=lam,edges=edge,normals=normals,
                pair_multiplicity=multiplicity,remap_multiplicity=remap,projection_clamp=clamp,
                cohesion_angles=True,cohesion_term=cohesion,regularization_term=regularization,
                adjusted_limiter=True,cell_positions=cells if source_cells else None))
        results.append((*c,*m,*r,cone,*shifts))
    for k,(actual,expected) in enumerate(zip(results[1],results[0])):
        torch.testing.assert_close(actual,expected,rtol=3e-5 if dtype==torch.float32 else 3e-11,atol=3e-5 if dtype==torch.float32 else 3e-11,msg=lambda msg:f'ACSPH channel{k}: {msg}')


def test_native_cone_obeys_frozen_membership_independently(monkeypatch):
    from test_acsphReferenceSolver import fixture
    from acsph_reference.diagnostic_state import map_tensors
    state,config,adjacency=map_tensors(fixture([[0.,0.],[.0001,.0002]],[0,0]),device=DEVICE)
    config.device=torch.device(DEVICE)
    cells=state.positions.clone();cells[1,0]+=.01
    normals=torch.tensor([[0.,1.],[0.,1.]],dtype=state.positions.dtype,device=DEVICE)
    lambdas=torch.full((2,),.5,dtype=state.positions.dtype,device=DEVICE)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    frozen=raw_surface(state,config,adjacency,lambdas,normals,cell_positions=cells,source_cells=True,stable_distance=True)
    live=raw_surface(state,config,adjacency,lambdas,normals,cell_positions=cells,source_cells=False,stable_distance=True)
    assert frozen[0]==1 and live[0]==0


@pytest.mark.parametrize('wall',[False,True])
def test_native_remap_count_is_independent_of_shift_count(monkeypatch,wall):
    from test_acsphReferenceCounting import pair
    from acsph_reference.diagnostic_state import map_tensors
    state,config,kwargs=map_tensors(pair(wall=wall),device=DEVICE)
    config.device=torch.device(DEVICE)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    source=shift.shift_and_remap(state,config,pair_multiplicity=3,remap_multiplicity=3,**kwargs)
    single_remap=shift.shift_and_remap(state,config,pair_multiplicity=3,remap_multiplicity=1,**kwargs)
    for i in [0,1,4,7]:assert torch.equal(source[i],single_remap[i])
    assert torch.count_nonzero(source[5])>0
    torch.testing.assert_close(single_remap[5]*3,source[5],rtol=2e-6,atol=1e-3)
    torch.testing.assert_close(single_remap[6]*3,source[6],rtol=2e-6,atol=1e-3)
    if wall:
        single_shift=shift.shift_and_remap(state,config,pair_multiplicity=1,remap_multiplicity=3,**kwargs)
        torch.testing.assert_close(source[0][0],state.positions.new_tensor([-.0003*3/4,0.]),rtol=2e-6,atol=1e-10)
        torch.testing.assert_close(single_shift[0][0],state.positions.new_tensor([-.0003/2,0.]),rtol=2e-6,atol=1e-10)
        assert torch.equal(source[5],single_shift[5])
