"""Contracts for private source-compatible execution and stable traversal."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pickle
import pytest
import torch
import warp as wp
from warp.types import vector
from warpSPHCore import AdjacencyList
from warpSPHCore.type_config import scalar_t, index_t, offset_t
from warpSPH.modules.artificialCompressible.dyngpusphShifting import source_cell_pair, surface_projection_weight
from warpSPH.modules.artificialCompressible.referenceExecution import ExecutionOptions
from warpSPH.modules.artificialCompressible.referenceExecution.qualified_reference import CoverageControl, QualifiedReference, SolveWorkspace
from warpSPH.modules.artificialCompressible.referenceExecution.cone import raw_surface, normalized_direction, cone_contains
from warpSPH.modules.artificialCompressible.referenceExecution.traversal import StageTraversal

cuda=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
vec2=vector(length=2,dtype=scalar_t)

@wp.kernel
def _original_predicates(positions:wp.array(dtype=vec2),cells:wp.array(dtype=vec2),
        supports:wp.array(dtype=scalar_t),kinds:wp.array(dtype=wp.int32),
        rows:wp.array(dtype=wp.int32),neighbors:wp.array(dtype=index_t),sourceCells:wp.bool,keep:wp.array(dtype=wp.int32)):
    n=wp.tid()
    i=rows[n]
    j=wp.int32(neighbors[n])
    keep[n]=0
    if i==j or kinds[j]==2:
        return
    R=supports[i]
    if sourceCells and not source_cell_pair(positions[i],cells[j],R,vec2(scalar_t(-.05),scalar_t(-.05)),1024,512,1):
        return
    r=positions[i]-positions[j]
    if wp.dot(r,r)>=R*R:
        return
    keep[n]=1


def test_policyContainsNoRuntimeScratch():
    policy=ExecutionOptions(Path('/tmp/result'),CoverageControl(),True)
    assert pickle.loads(pickle.dumps(policy))==policy
    assert policy.convergence_sample=='last-stage'
    sampled=replace(policy,convergence_sample='combined-position')
    assert pickle.loads(pickle.dumps(sampled))==sampled
    with pytest.raises(ValueError,match='convergence sample'):
        replace(policy,convergence_sample='unknown')
    assert policy.acoustic_damping is True
    no_damper=replace(policy,acoustic_damping=False)
    assert pickle.loads(pickle.dumps(no_damper))==no_damper
    with pytest.raises(ValueError,match='explicit boolean'):
        replace(policy,acoustic_damping=0)
    assert policy.native_precision_stage==policy.native_normal_sum=='source'
    with pytest.raises(ValueError,match='tested separately'):
        replace(policy,native_precision_stage='cone',native_normal_sum='compensated')
    assert set(vars(policy))=={'output','coverage','compact','pressure_trim','cone_angles','projection_clamp','point_implicit','remap_count','shift_count','cohesion_angles','shift_history','cell_membership','shift_cache','capture_coverage_failure','allow_periodic','position_bdf','position_update','position_form','remap_velocity','remap_pressure','shift_cohesion','shift_regularization','pressure_balance','geometry_rounding','field_rounding','shift_limiter','pair_distance','convergence_sample','native_precision_stage','native_normal_sum','acoustic_damping'}


def test_stageObserverCannotEnterGraphExecution(tmp_path):
    def observer(**stage):
        raise AssertionError('A host observer entered graph execution')
    solver=QualifiedReference(tmp_path,stage_observer=observer)
    problem=SimpleNamespace(schemeConfig=SimpleNamespace(cudaGraph=True))
    with pytest.raises(ValueError,match='requires eager diagnostic execution'):
        solver.solve(problem,None,None,None)


def test_frozenConeCoordinatesAreRequired():
    with pytest.raises(TypeError,match='cell_positions'):
        raw_surface(None,None,None,None,None)


def test_badCoverageCannotDisableTheGuard():
    for kwargs in [dict(initial_scale=0),dict(max_attempts=0),dict(initial_scale=9,max_scale=8)]:
        with pytest.raises(ValueError):CoverageControl(**kwargs)


@cuda
@pytest.mark.parametrize('source_cells',[True,False])
def test_compactionPreservesOrderMultiplicityAndReplayedGeometry(source_cells):
    # Empty, partial-warp and multi-warp rows, including duplicate neighbors.
    lengths=[0,1,31,32,33,64,65]
    device='cuda:0';n=len(lengths);dtype=torch.float32
    positions=torch.tensor([[-.0499,-.0499],[-.0471,-.0499],[-.0501,-.0499],
        [-.0438,-.0499],[-.0499,-.0471],[-.0499,-.0468],[-.0499,-.0499]],device=device,dtype=dtype)
    cells=positions.clone();cells[3,0]=-.040;cells[2,0]=-.0501
    kinds=torch.tensor([0,0,1,0,0,0,2],device=device,dtype=torch.int32)
    supports=torch.full((n,),.003,device=device,dtype=dtype)
    counts=torch.tensor(lengths,device=device,dtype=torch.int32)
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)[:-1])).to(torch.int32)
    rows=torch.repeat_interleave(torch.arange(n,device=device,dtype=torch.int32),counts)
    neighbors=((torch.arange(int(counts.sum()),device=device)*5+2)%n).to(torch.int32)
    candidate=AdjacencyList(paddedI=None,paddedJ=neighbors,numNeighbors=counts,edgeOffsets=offsets,numRows=n,numCols=n,numEdges=neighbors.numel())
    traversal=StageTraversal(candidate)
    keep=torch.empty_like(neighbors,dtype=torch.int32)
    def check():
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
            wp.launch(_original_predicates,dim=neighbors.numel(),inputs=[wp.from_torch(positions,dtype=vec2),wp.from_torch(cells,dtype=vec2),wp.from_torch(supports),wp.from_torch(kinds),wp.from_torch(rows),wp.from_torch(neighbors),source_cells,wp.from_torch(keep)],device=device)
        selected=traversal.select(positions,supports,kinds,cells,source_cells=source_cells)
        for i in range(n):
            begin=int(offsets[i]);count=int(counts[i])
            expected=neighbors[begin:begin+count][keep[begin:begin+count].bool()]
            actual=selected.paddedJ[begin:begin+int(selected.numNeighbors[i])]
            assert torch.equal(actual,expected),(i,actual,expected)
    check()
    # Use the production wrapper's shared Torch/Warp stream guard, including
    # its independent eager validation; a bare Torch capture has no Warp scope.
    from warpSPH.utils.cudaGraph import GraphedTensorFunction
    graph=GraphedTensorFunction(lambda x:(traversal.select(x,supports,kinds,cells,source_cells=source_cells).numNeighbors,),
        'stable reference traversal',validate=True)
    for shift in [0.,.001,-.001,.003,0.]:
        positions[0,0]=-.0499+shift
        replay_counts=graph(positions)[0]
        assert graph.graph is not None and graph.disabled is None
        replay_neighbors=traversal.selected.paddedJ.clone()
        check()
        assert torch.equal(replay_counts,traversal.selected.numNeighbors)
        for i in range(n):
            begin=int(offsets[i]);count=int(replay_counts[i])
            assert torch.equal(replay_neighbors[begin:begin+count],traversal.selected.paddedJ[begin:begin+count])


def _trim_problem(permutation=None):
    # Sorting by source cell puts walls first; accepted storage puts them last.
    # Applying the sorted fluid mask to this storage therefore includes walls.
    kinds=torch.tensor([0]*20+[1]*4,dtype=torch.int32)
    positions=torch.zeros((24,2));positions[:,1]=-.04
    positions[:20,0]=torch.arange(20)*.003+.01
    positions[20:,0]=-.04+torch.arange(4)*.003
    pressures=torch.cat((torch.arange(1,21),torch.arange(1000,1004))).float()
    if permutation is not None:
        kinds=kinds[permutation];positions=positions[permutation];pressures=pressures[permutation]
    state=SimpleNamespace(kinds=kinds)
    problem=SimpleNamespace(state=state)
    workspace=SolveWorkspace.from_problem(problem,positions)
    fluid=(kinds==0).nonzero().squeeze(1)
    return workspace,fluid,pressures,torch.ones((24,2)),torch.ones((24,2))*2


def test_pressureTrimSelectsActualFluidAndIsInvariantToParticlePermutation(tmp_path):
    corrected=QualifiedReference(tmp_path/'corrected',pressure_trim='stable-id')
    source=QualifiedReference(tmp_path/'source')
    reference=None
    for permutation in [None,torch.tensor(list(range(23,-1,-1))),torch.randperm(24,generator=torch.Generator().manual_seed(17))]:
        workspace,fluid,p,r,v=_trim_problem(permutation)
        full=corrected.residual_metrics(workspace,r,p,v,fluid,20,.1,1000.,100.)
        assert torch.equal(full,source.residual_metrics(workspace,r,p,v,fluid,20,.1,1000.,100.))
        metric=corrected.residual_metrics(workspace,r,p,v,fluid,20,.1,1000.,100.,trim=True)
        expected=torch.log10(torch.arange(1,20,dtype=torch.float64).square().sum().sqrt()/19*.1/(1000*.01*100**2))
        assert metric[1]==expected
        if reference is None:
            reference=metric
            literal=source.residual_metrics(workspace,r,p,v,fluid,20,.1,1000.,100.,trim=True)
            assert literal[1]>metric[1]+1
        else:assert torch.equal(metric,reference)


def test_pressureTrimOptionIsSerializableAndRejectsUnknownPolicy():
    policy=ExecutionOptions(Path('/tmp/result'),pressure_trim='stable-id')
    assert pickle.loads(pickle.dumps(policy))==policy
    with pytest.raises(ValueError,match='pressure-trim'):
        ExecutionOptions(Path('/tmp/result'),pressure_trim='unknown')


@wp.kernel
def _cone_geometry_contract(normals:wp.array(dtype=vec2),directions:wp.array(dtype=vec2),
        source:wp.array(dtype=wp.int32),corrected:wp.array(dtype=wp.int32)):
    i=wp.tid()
    cosine=wp.dot(normalized_direction(normals[i]),normalized_direction(directions[i]))
    source[i]=wp.int32(cone_contains(cosine,False))
    corrected[i]=wp.int32(cone_contains(cosine,True))


def test_coneAnglesHandleAlignmentScaleAndDegenerateDirections():
    n=torch.tensor([[1.,0.],[3.,0.],[-2.,0.],[0.,0.],[1e-30,0.],[1e30,0.],[float('nan'),0.]])
    d=torch.ones_like(n);d[:,1]=0
    a=torch.empty(len(n),dtype=torch.int32);b=torch.empty_like(a)
    wp.launch(_cone_geometry_contract,dim=len(n),inputs=[wp.from_torch(n,dtype=vec2),wp.from_torch(d,dtype=vec2),wp.from_torch(a),wp.from_torch(b)],device='cpu')
    assert a.tolist()==[0,0,0,0,0,0,0]
    assert b.tolist()==[1,1,0,0,1,1,0]
    with pytest.raises(ValueError,match='cone-angle'):
        ExecutionOptions(Path('/tmp/result'),cone_angles='unknown')


@wp.kernel
def _projection_contract(distance:wp.array(dtype=scalar_t),source:wp.array(dtype=scalar_t),corrected:wp.array(dtype=scalar_t)):
    i=wp.tid()
    source[i]=surface_projection_weight(distance[i],scalar_t(1.0),False)
    corrected[i]=surface_projection_weight(distance[i],scalar_t(1.0),True)


def test_projectionClampBoundsAndDistanceWeight():
    d=torch.tensor([-.1,0.,.25,.5,.75,1.,2.]);a=torch.empty_like(d);b=torch.empty_like(d)
    wp.launch(_projection_contract,dim=len(d),inputs=[wp.from_torch(d),wp.from_torch(a),wp.from_torch(b)],device='cpu')
    assert a.tolist()==[1.,1.,1.,1.,1.,0.,0.]
    assert b.tolist()==[1.,1.,.75,.5,.25,0.,0.]
    with pytest.raises(ValueError,match='projection-clamp'):
        ExecutionOptions(Path('/tmp/result'),projection_clamp='unknown')


def test_coneRepairChangesActualAlignedPairWithFrozenCells():
    from warpSPH.systems.artificialCompressible import ArtificialCompressibleState
    from warpSPH.configurations.simulationConfig import SimulationConfig
    from warpSPH.utils.domain import buildDomainDescription
    from warpSPHCore import get_torch_precision
    dtype=get_torch_precision();positions=torch.tensor([[0.,0.],[.0005,0.]],dtype=dtype)
    state=ArtificialCompressibleState(positions=positions,velocities=torch.zeros_like(positions),
        pressures=torch.zeros(2,dtype=dtype),densities=torch.full((2,),1000.,dtype=dtype),
        masses=torch.full((2,),.0005625,dtype=dtype),supports=torch.full((2,),.003,dtype=dtype),
        kinds=torch.zeros(2,dtype=torch.int32),materials=torch.zeros(2,dtype=torch.int32),
        UIDs=torch.arange(2,dtype=torch.int32),UIDcounter=2)
    config=SimulationConfig(device=torch.device('cpu'),dtype=dtype,dim=2,dx=.00075,
        domain=buildDomainDescription(l=1.,dim=2,periodic=False,device='cpu',dtype=dtype))
    adjacency=AdjacencyList(paddedI=None,paddedJ=torch.tensor([1,0],dtype=torch.int32),
        numNeighbors=torch.ones(2,dtype=torch.int32),edgeOffsets=torch.arange(2,dtype=torch.int32),
        numRows=2,numCols=2,numEdges=2)
    lambdas=torch.full((2,),.5,dtype=dtype);normals=torch.tensor([[1.,0.],[-1.,0.]],dtype=dtype)
    source=raw_surface(state,config,adjacency,lambdas,normals,cell_positions=positions)
    corrected=raw_surface(state,config,adjacency,lambdas,normals,cell_positions=positions,normalized_angles=True)
    assert source.tolist()==[1.,1.]
    assert corrected.tolist()==[0.,0.]
