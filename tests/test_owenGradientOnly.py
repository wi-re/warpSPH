"""Bitwise parity for the unused Owen value moment fast path."""
from copy import copy
from math import pi, sqrt
from types import SimpleNamespace

import pytest
import torch

from warpSPHCore import (
    DomainDescription, KernelFunctions, OperationProperties, ParticleState,
    SupportScheme, buildVerletList, get_torch_precision,
)
from warpSPH.configurations import CRKSPHConfig, MaterialConfig
from warpSPH.modules.adaptiveSupport import optimalSupportOwen as owen
from warpSPH.modules.adaptiveSupport.wp_psi0 import _computePsiHWarp, computePsi0Warp
from warpSPH.native import backend


pytestmark = pytest.mark.skipif(owen.BACKEND != 'warp' or backend() != 'warp', reason='Warp-specific eager optimization')


def _problem(kernel, device='cpu', dim=2):
    dtype = get_torch_precision()
    axis = (torch.arange(8, dtype=dtype, device=device) + .5) / 8. - .5
    positions = torch.stack(torch.meshgrid(*([axis] * dim), indexing='xy'), dim=-1).reshape(-1, dim)
    positions[:, 0] += .008 * torch.sin(31. * positions[:, -1])
    supports = .44 + .04 * torch.sin(20. * positions[:, 0])
    state = ParticleState(positions, supports, torch.full_like(supports, 1./len(positions)),
                          torch.zeros(len(supports), dtype=torch.int32, device=device), torch.ones_like(supports))
    domain = DomainDescription(axis.new_full((dim,), -.5), axis.new_full((dim,), .5),
                               torch.ones(dim, dtype=torch.bool, device=device), dim)
    cfg = SimpleNamespace(domain=domain, targetNeighbors=pi*4.53**2, kernel=kernel,
                          supportMode=SupportScheme.KernelMeanSymmetric, verletScale=sqrt(2))
    adjacency = buildVerletList(state, domain, verletScale=cfg.verletScale,
                                supportMode=SupportScheme.SuperSymmetric, backend='warp')
    return state, cfg, adjacency


def _equal_bits(a, b):
    integer = torch.int64 if a.dtype == torch.float64 else torch.int32
    assert torch.equal(a.view(integer), b.view(integer))


@pytest.mark.parametrize('kernel', [KernelFunctions.QuinticSpline, KernelFunctions.B7])
@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')),
])
@pytest.mark.parametrize('dim', [1, 2, 3])
def test_gradient_moment_only_matches_the_two_output_operator(kernel, device, dim):
    from warpSPHCore import setNeighborLanes

    state, cfg, adjacency = _problem(kernel, device, dim)
    op = OperationProperties(kernel=kernel, supportMode=SupportScheme.Gather)
    try:
        for lanes in ((None, 1, 32) if device == 'cuda' else (None,)):
            setNeighborLanes(lanes)
            _, full = computePsi0Warp(state, op, cfg.domain, adjacency=adjacency)
            fast = _computePsiHWarp(state, op, cfg.domain, adjacency)
            _equal_bits(fast, full)
    finally:
        setNeighborLanes(None)


def test_eager_solve_routes_only_primal_state_and_preserves_support(monkeypatch):
    state, cfg, adjacency = _problem(KernelFunctions.QuinticSpline)
    settings = CRKSPHConfig(adaptiveSupportIterations=1)
    calls = []
    fast = owen._computePsiHWarp

    def counted(*args):
        calls.append(1)
        return fast(*args)

    monkeypatch.setattr(owen, '_computePsiHWarp', counted)

    def solve(particles):
        return owen.evaluateOptimalSupportOwen(
            particles, cfg, settings, adjacency=adjacency,
            validateOnce=True, computeDensity=False)

    fast_result = solve(copy(state))
    assert calls
    monkeypatch.setattr(owen, '_usesGradientOnly', lambda *_: False)
    reference = solve(copy(state))
    _equal_bits(fast_result[1], reference[1])
    for actual, expected in zip(fast_result[3], reference[3], strict=True):
        _equal_bits(actual, expected)

    monkeypatch.undo()
    assert not owen._usesGradientOnly(state, adjacency, 'native')
    differentiated = copy(state)
    differentiated.supports = state.supports.clone().requires_grad_()
    assert not owen._usesGradientOnly(differentiated, adjacency, 'warp')
    with torch.autograd.forward_ad.dual_level():
        differentiated.supports = torch.autograd.forward_ad.make_dual(
            state.supports, torch.ones_like(state.supports))
        assert not owen._usesGradientOnly(differentiated, adjacency, 'warp')


@pytest.mark.parametrize('fallback', ['core', 'density', 'listBuilder', 'materials', 'reverseAD', 'forwardAD'])
def test_generic_operator_is_used_for_excluded_routes(monkeypatch, fallback):
    state, cfg, adjacency = _problem(KernelFunctions.QuinticSpline)
    settings = CRKSPHConfig(adaptiveSupportIterations=1)
    options = dict(adjacency=adjacency, validateOnce=True, computeDensity=False)

    class GenericOperatorReached(Exception):
        pass

    def reference(*args, **kwargs):
        raise GenericOperatorReached

    monkeypatch.setattr(owen, 'computePsi0Warp', reference)
    if fallback == 'core':
        monkeypatch.setattr(owen, 'BACKEND', 'native')
    elif fallback == 'density':
        options['computeDensity'] = True
    elif fallback == 'listBuilder':
        options['listBuilder'] = buildVerletList
    elif fallback == 'materials':
        settings.materials = [MaterialConfig()]
    elif fallback == 'reverseAD':
        state.supports = state.supports.clone().requires_grad_()

    with torch.autograd.forward_ad.dual_level():
        if fallback == 'forwardAD':
            state.supports = torch.autograd.forward_ad.make_dual(
                state.supports, torch.ones_like(state.supports))
        with pytest.raises(GenericOperatorReached):
            owen.evaluateOptimalSupportOwen(state, cfg, settings, **options)
