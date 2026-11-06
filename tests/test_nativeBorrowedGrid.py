"""Native consumers of fixed/eager Warp grids keep row order and GPU ownership."""
from dataclasses import replace
import os
import pytest
import torch
import warpSPHCore as sph
from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots, buildFixed
from warpSPHCore.radiusSearch.compactHash.buildHashmap import buildCompactHashMap
from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
from warpSPH.modules.adaptiveSupport.wp_omega import computeOmegaWarp
from warpSPH.modules.liu.wp_mat import computeLiuMatricesWarp

DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')
DTYPE = sph.get_torch_precision()


def fixture(dim, radius, periodic=True, n=19):
    rng = torch.Generator().manual_seed(211 + dim)
    def state(count):
        rnd = lambda shape: torch.rand(shape, generator=rng, dtype=DTYPE).to(DEVICE)
        return sph.ParticleState(rnd((count, dim)), radius * (.6 + .4 * rnd((count,))),
            .7 + rnd((count,)), torch.arange(count, device=DEVICE, dtype=torch.int32) % 3,
            1 + .2 * rnd((count,)))
    q, r = state(7), state(n)
    domain = sph.DomainDescription(q.positions.new_zeros(dim), q.positions.new_ones(dim),
        torch.full((dim,), periodic, device=DEVICE, dtype=torch.bool), dim)
    slots = makeHashMapSlots(n, domain, radius, device=DEVICE, dtype=DTYPE, hashMapLength=1)
    slots.positions.copy_(r.positions); slots.supports.copy_(r.supports)
    grid = buildFixed(slots)
    props = sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,
        supportMode=sph.SupportScheme.SuperSymmetric, operationMode=sph.OperationDirection.AllToAll)
    ids = torch.arange(n, device=DEVICE, dtype=sph.get_torch_index_dtype()).repeat(7)
    full = sph.AdjacencyList(None, ids, torch.full((7,), n, device=DEVICE, dtype=torch.int32),
        torch.arange(7, device=DEVICE, dtype=sph.get_torch_offset_dtype()) * n, 7, n, numEdges=7*n)
    return q, r, domain, props, slots, grid, full


def calls(q, r, domain, props, adjacency):
    kw = dict(referenceParticles=r, operationProperties=props, domain=domain, adjacency=adjacency)
    psi = computePsi0Warp(q, **kw)
    omega = computeOmegaWarp(q, **kw)
    liu = computeLiuMatricesWarp(q.positions.contiguous(), r, r.densities,
        replace(props, operationMode=sph.OperationDirection.FluidToGhost), domain, adjacency=adjacency)
    return *psi, omega, *liu


def close(actual, expected):
    for a, b in zip(actual, expected):
        if a.dtype == torch.int32:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            torch.testing.assert_close(a, b, rtol=3e-5 if DTYPE == torch.float32 else 3e-11,
                                      atol=3e-5 if DTYPE == torch.float32 else 3e-11)


@pytest.mark.parametrize('dim', [1, 2, 3])
@pytest.mark.parametrize('radius', [.19, .43, .9])
@pytest.mark.parametrize('periodic', [False, True])
def test_grid_matches_all_pairs_with_collisions_and_short_periodic_axes(monkeypatch, dim, radius, periodic):
    q, r, domain, props, slots, grid, full = fixture(dim, radius, periodic)
    # One hash bucket deliberately collides every occupied cell. Reverse its
    # entries: borrowed eager grids do not promise a sorted collision bucket.
    entries = int(grid.hashTable[0, 1])
    grid.sortedCellTable[:entries] = grid.sortedCellTable[:entries].flip(0).clone()
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'native')
    expected = calls(q, r, domain, props, full)
    # A borrowed grid must never invoke a new variable-sized radius search.
    def no_search(*args, **kwargs):
        raise AssertionError('borrowed-grid call rebuilt particle adjacency')
    monkeypatch.setattr('warpSPH.modules.adaptiveSupport.native.nt_support.prepare_adjacency', no_search)
    monkeypatch.setattr('warpSPH.modules.liu.native.nt_liu.prepare_adjacency', no_search)
    close(calls(q, r, domain, props, grid), expected)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'warp')
    close(calls(q, r, domain, props, grid), expected)


@pytest.mark.parametrize('dim', [1, 2, 3])
def test_eager_grid_and_unwrapped_queries_keep_input_order(monkeypatch, dim):
    q, r, domain, props, slots, grid, full = fixture(dim, .22)
    q.positions[0] += 2.; q.positions[1] -= 1.
    grid = buildCompactHashMap(q.positions, r.positions, q.supports, r.supports,
        domain.periodic, domain, mode=props.supportMode, hashMapLength=1)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'native')
    close(calls(q, r, domain, props, grid), calls(q, r, domain, props, full))
    permutation = torch.tensor([5, 1, 6, 0, 3, 2, 4], device=DEVICE)
    ordered = replace(q, positions=q.positions[permutation], supports=q.supports[permutation],
        masses=q.masses[permutation], densities=q.densities[permutation], kinds=q.kinds[permutation])
    expected = tuple(x[permutation] for x in calls(q, r, domain, props, grid))
    close(calls(ordered, r, domain, props, grid), expected)


def test_empty_reference_grid_has_zero_moments_and_no_neighbor_loads(monkeypatch):
    q, r, domain, props, slots, grid, full = fixture(2, .43)
    r = replace(r, positions=r.positions[:0], supports=r.supports[:0], masses=r.masses[:0],
                densities=r.densities[:0], kinds=r.kinds[:0])
    grid = replace(grid, sortIndex=grid.sortIndex[:0], hashTable=torch.zeros_like(grid.hashTable),
                   sortedCellTable=grid.sortedCellTable[:0])
    full = replace(full, paddedJ=full.paddedJ[:0], numNeighbors=torch.zeros_like(full.numNeighbors),
                   edgeOffsets=torch.zeros_like(full.edgeOffsets), numCols=0, numEdges=0)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'native')
    close(calls(q, r, domain, props, grid), calls(q, r, domain, props, full))


def test_observation_population_can_exceed_reference_population(monkeypatch):
    q, r, domain, props, slots, grid, full = fixture(2, .43, n=3)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'native')
    close(calls(q, r, domain, props, grid), calls(q, r, domain, props, full))
    with pytest.raises(ValueError, match='query correction prefix'):
        computeLiuMatricesWarp(q.positions, r, r.densities, props, domain, adjacency=grid,
            renormalizationState=torch.eye(2, device=DEVICE, dtype=DTYPE).repeat(3, 1, 1))


@pytest.mark.skipif(DEVICE != 'cuda', reason='requires CUDA graph capture')
def test_grid_capture_rebuilds_and_replays_changed_geometry(monkeypatch, capture_without_device_gc):
    q, r, domain, props, slots, grid, full = fixture(2, .43)
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', 'native')
    def body():
        slots.positions.copy_(r.positions); slots.supports.copy_(r.supports)
        buildFixed(slots)
        return calls(q, r, domain, props, grid)
    stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body(); body()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = body()
    for step in range(3):
        r.positions.add_(.13); q.positions.sub_(.07)
        r.supports.mul_(.97); q.supports.mul_(.98)
        graph.replay()
        close(actual, calls(q, r, domain, props, full))
