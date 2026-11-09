"""Q7 physical support is fixed; current cells must not lose supported pairs."""
from pathlib import Path
import pytest
import torch
import warp as wp
from warpSPHCore import scalar_t
from warpSPH.modules.artificialCompressible.dyngpusphShifting import vec2,source_cell_pair,shift_and_remap
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions


@wp.kernel
def membership(x:wp.array(dtype=vec2),old:wp.array(dtype=vec2),source:wp.array(dtype=wp.int32),live:wp.array(dtype=wp.int32)):
    j=wp.tid()+1
    xi=x[0];r=xi-x[j];physical=wp.dot(r,r)<scalar_t(.003*.003)
    source[j-1]=wp.int32(physical and source_cell_pair(xi,old[j],scalar_t(.003),vec2(scalar_t(-.05),scalar_t(-.05)),1024,512,1))
    live[j-1]=wp.int32(physical and source_cell_pair(xi,x[j],scalar_t(.003),vec2(scalar_t(-.05),scalar_t(-.05)),1024,512,1))


def test_subsupport_cell_crossing_restores_pair_without_widening_physical_support():
    # Neighbor moves only .31 mm, well within existing .75R motion guard.
    x=torch.tensor([[.0611,0.],[.0583,0.],[.0579,0.]])
    old=x.clone();old[1,0]=.05799
    source=torch.empty(2,dtype=torch.int32);live=torch.empty_like(source)
    wp.launch(membership,dim=2,inputs=[wp.from_torch(x,dtype=vec2),wp.from_torch(old,dtype=vec2),wp.from_torch(source),wp.from_torch(live)],device='cpu')
    assert source.tolist()==[0,0] and live.tolist()==[1,0]


def test_current_cell_operator_matches_unrestricted_physical_neighbor_operator():
    from test_acsphReferenceSolver import fixture
    from warpSPH.modules.artificialCompressible import dyngpusphOperators as ops
    state,config,adj=fixture([[.0611,0.],[.0583,0.],[.0611,.00075],[.06185,0.]],[0,0,0,0])
    state.pressures[:]=torch.tensor([0.,100.,200.,300.])
    old=state.positions.clone();old[1,0]=.05799
    stale=ops.moments(state,config,adj,cell_positions=old)
    live=ops.moments(state,config,adj,cell_positions=state.positions)
    complete=ops.moments(state,config,adj)
    assert all(torch.equal(x,y) for x,y in zip(live,complete))
    assert any(not torch.equal(x,y) for x,y in zip(stale,complete))


def test_current_shift_cells_match_complete_shift_and_unknown_policy_is_rejected():
    from test_acsphReferenceCounting import pair
    state,config,kwargs=pair()
    live=shift_and_remap(state,config,cell_positions=state.positions,**kwargs)
    complete=shift_and_remap(state,config,**kwargs)
    assert all(torch.equal(x,y) for x,y in zip(live,complete))
    with pytest.raises(ValueError,match='cell-membership'):
        ExecutionOptions(Path('/tmp/live-membership'),cell_membership='unknown')


def test_live_cone_does_not_apply_source_membership_filter():
    from test_acsphReferenceSolver import fixture
    from warpSPH.modules.artificialCompressible.referenceExecution.cone import raw_surface
    state,config,adj=fixture([[.0611,0.],[.0616,0.]],[0,0])
    old=state.positions.clone();old[1,0]=.05799
    lambdas=torch.full((2,),.5);normals=torch.tensor([[.8,.6],[-.8,.6]])
    source=raw_surface(state,config,adj,lambdas,normals,cell_positions=old)
    live=raw_surface(state,config,adj,lambdas,normals,cell_positions=old,source_cells=False)
    assert source[0]==1 and live[0]==0
