"""Independent reduction and directional controls for the 2D FP32 rollout."""
from dataclasses import replace
import math
import pytest
import torch
import warpSPHCore as sph
from warpSPH.enumTypes import DensityDiffusionScheme
from test_nativeDeltaDensityAD import case, equation, bars
from _liu_contract import close


def one_reference(ctx, j):
    a = ctx.adjacency
    n = len(ctx.query.positions)
    return replace(a, paddedJ=a.paddedJ.new_full((n,), j),
                   numNeighbors=a.numNeighbors.new_ones(n),
                   edgeOffsets=torch.arange(n, device=a.edgeOffsets.device,
                                            dtype=a.edgeOffsets.dtype), numEdges=n)


def exact_pair_sum(values):
    return values.new_tensor([math.fsum(row) for row in values.detach().cpu().T.tolist()])


@pytest.mark.parametrize('scheme', list(DensityDiffusionScheme))
@pytest.mark.parametrize('grid', [False, True])
def test_independent_2d_directional_and_transpose_products(scheme, grid):
    ctx, v, states, run = case(2, correction='all', use_field=bool(scheme.value % 2), scheme=scheme)
    adjacency = ctx.adjacency
    if grid:
        from warpSPHCore.radiusSearch import buildCompactHashMap
        q, r, d = states(v)
        with torch.no_grad():
            adjacency = buildCompactHashMap(q.positions.detach(), r.positions.detach(),
                q.supports.detach(), r.supports.detach(), d.periodic, d,
                mode=ctx.properties.supportMode)
    y = run(v, adjacency=adjacency)
    seed = torch.sin(torch.arange(len(y), device=y.device, dtype=y.dtype) + .3)
    gradient = bars(y, v, seed)
    direction = tuple(torch.sin(torch.arange(x.numel(), device=x.device, dtype=x.dtype)
                      .reshape_as(x) + k + .4) * .001 for k, x in enumerate(v))
    with torch.autograd.forward_ad.dual_level():
        primal, tangent = torch.autograd.forward_ad.unpack_dual(run(tuple(
            torch.autograd.forward_ad.make_dual(x, t) for x, t in zip(v, direction)),
            adjacency=adjacency))
    close(primal, y)
    close((seed.double() * tangent.double()).sum().to(y),
          sum((g.double() * t.double()).sum() for g, t in zip(gradient, direction)).to(y))
    independent = lambda values: equation(values, ctx, correction='all',
        use_field=bool(scheme.value % 2), scheme=scheme)
    inputs = tuple(x.detach().double() for x in v)
    directions = tuple(x.double() for x in direction)
    close(y, independent(inputs).to(y))
    eps = 1e-5
    difference = (independent(tuple(x + eps*t for x, t in zip(inputs, directions))) -
                  independent(tuple(x - eps*t for x, t in zip(inputs, directions)))) / (2*eps)
    torch.testing.assert_close(tangent.double(), difference, atol=3e-5, rtol=1e-3)
    torch.testing.assert_close(sum((g.double()*t).sum() for g, t in zip(gradient, directions)),
                               (seed.double()*difference).sum(), atol=3e-5, rtol=1e-3)


@pytest.mark.parametrize('kernel', list(sph.KernelFunctions))
def test_2d_kernel_row_matches_independent_sum_of_pair_values(kernel):
    ctx, v, _, run = case(2, correction='all', use_field=True, kernel=kernel)
    pairs = torch.stack([run(v, adjacency=one_reference(ctx, j))
                         for j in range(len(ctx.reference.positions))])
    close(run(v), exact_pair_sum(pairs))


@pytest.mark.parametrize('overflow', [False, True])
def test_actual_scalar_cancellation_and_exceptional_overflow(overflow):
    ctx, values, _, run = case(2, correction='raw', use_field=True,
                              scheme=DensityDiffusionScheme.densityOnly)
    if values[0].dtype != torch.float32:
        pytest.skip('FP32 paired-sum and intermediate-overflow contract')
    v = [x.detach().clone() for x in values]
    v[0][:] = v[0].new_tensor([.25, .25])
    v[1][:] = v[1].new_tensor([.375, .25])
    v[2].fill_(.5)
    v[3].fill_(.5)
    v[5].fill_(float(2**117) if overflow else 1)
    v[6].fill_(1)
    v[7].fill_(1)
    v[14].zero_()
    v[15].zero_()
    if overflow:
        v[15][:5] = 1
        v[15][5:10] = -1
    else:
        v[15][:3] = v[15].new_tensor([2**24, 1, -2**24])
    pairs = torch.stack([run(v, adjacency=one_reference(ctx, j))
                         for j in range(len(ctx.reference.positions))])
    assert torch.isfinite(pairs).all()
    expected = exact_pair_sum(pairs)
    torch.testing.assert_close(run(v), expected, atol=0, rtol=0)
    plain = torch.zeros_like(expected)
    for value in pairs:
        plain += value
    assert not torch.equal(plain, expected)
    if overflow:
        assert torch.isinf(plain).all()
    else:
        assert expected.abs().min() > 0
