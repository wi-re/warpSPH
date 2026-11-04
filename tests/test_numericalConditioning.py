"""Small pressure signals must survive normalization and backend reduction."""
import os
import math
import pytest
import torch
import warpSPHCore as sph
from warpSPHCore.autograd.lanes import setNeighborLanes
from warpSPHCore.coreOperations.native.wrapper import sphOperation
from warpSPH.modules.mdbc.english2025 import _boundaryDensity
from warpSPH.modules.eos.weaklyCompressible import stiffTaitEOS, murnaghanEOS

DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


@pytest.mark.parametrize('rho0', [1., 1000.])
def test_centered_wall_pressure_with_nonunit_rest_density(rho0):
    dtype = sph.get_torch_precision()
    rho = torch.full((9,), rho0, dtype=dtype, device=DEVICE)
    step = torch.nextafter(rho, torch.full_like(rho, math.inf)) - rho
    rho = rho + step * rho.new_tensor([1, 1, -1, 0, 2, -1, 1, 0, 1])
    x = torch.linspace(-.3, .3, 9, dtype=dtype, device=DEVICE)
    pos = torch.stack((x, torch.zeros_like(x)), -1)
    q = sph.ParticleState(pos.new_zeros(1, 2), pos.new_ones(1), pos.new_ones(1),
                          torch.full((1,), 2, dtype=torch.int32, device=DEVICE), rho[:1])
    r = sph.ParticleState(pos, pos.new_ones(9), pos.new_full((9,), .1),
                          torch.zeros(9, dtype=torch.int32, device=DEVICE), rho)
    domain = sph.DomainDescription(pos.new_full((2,), -2), pos.new_full((2,), 2),
                                    torch.zeros(2, dtype=torch.bool, device=DEVICE), 2)
    adj = sph.AdjacencyList(None, torch.arange(9, dtype=sph.get_torch_index_dtype(), device=DEVICE),
        torch.full((1,), 9, dtype=torch.int32, device=DEVICE),
        torch.zeros(1, dtype=sph.get_torch_offset_dtype(), device=DEVICE), 1, 9, numEdges=9)
    props = sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,
        operation=sph.WarpOperation.Interpolate, supportMode=sph.SupportScheme.SuperSymmetric,
        operationMode=sph.OperationDirection.FluidToGhost)
    radius = pos.double().norm(dim=-1)
    weights = .1 / rho.double() * (7/math.pi) * (1-radius)**4 * (1+4*radius)
    expected = (weights*(rho.double()-rho0)).sum()/weights.sum()*47.**2
    try:
        for backend, lanes in [('warp', 1), ('warp', 8), ('warp', 32), ('native', 1)]:
            setNeighborLanes(lanes)
            def gather(field):
                return sphOperation(q, props, domain, referenceParticles=r, referenceValues=field,
                                    adjacency=adj, backend=backend)
            M, delta = gather(torch.ones_like(rho)), gather(rho-rho0)
            v = pos.new_zeros(1, 2)
            result = _boundaryDensity(M, delta, torch.tensor([9], device=DEVICE), v, v, v, rho0, 47., False)
            torch.testing.assert_close(result[4].double(), expected.expand(1), rtol=3e-6, atol=0.)
    finally:
        setNeighborLanes(None)


def test_wall_trust_regularization_and_hydrostatic_contract():
    dtype = sph.get_torch_precision()
    M = torch.tensor([0., 1e-35, 1., 1.], dtype=dtype, device=DEVICE)
    D = M * .02
    n = torch.tensor([0, 5, 4, 5], device=DEVICE)
    g = M.new_tensor([[0., -2.]]).expand(4, 2)
    zero = torch.zeros_like(g)
    rel = M.new_tensor([[0., 1.]]).expand(4, 2)
    a = _boundaryDensity(M, D, n, g, zero, rel, 2., 3., False)
    b = _boundaryDensity(M, D, n, g, zero, rel, 2., 3., True)
    expected_delta = (D.double() / (M.double()+1e-30)) * (n >= 5)
    torch.testing.assert_close(a[4].double(), 9.*expected_delta, rtol=3e-6, atol=1e-30)
    torch.testing.assert_close(a[5], a[4]-4.)
    torch.testing.assert_close(b[5], b[4])
    assert a[0][0] == 2. and b[0][0] == 2.
    assert a[4][2] == 0.
    assert bool(torch.isfinite(a[0]).all())


@pytest.mark.parametrize('rho0', [1., 1000.])
@pytest.mark.parametrize('exponent', [1., 1.4, 7.])
def test_near_rest_power_eos_and_derivative(rho0, exponent):
    dtype = sph.get_torch_precision()
    rho = torch.full((5,), rho0, dtype=dtype, device=DEVICE)
    eps = torch.nextafter(rho, torch.full_like(rho, math.inf))-rho
    rho = (rho+eps*rho.new_tensor([-2., -1., 0., 1., 2.])).requires_grad_()
    c = 47.
    y = stiffTaitEOS(rho, rho0, c, exponent)
    delta = (rho.detach().double()-rho0)/rho0
    expected = rho0*c*c/exponent*torch.expm1(exponent*torch.log1p(delta))
    torch.testing.assert_close(y.double(), expected, rtol=3e-6, atol=0.)
    grad, = torch.autograd.grad(y.sum(), rho)
    analytic = c*c*(rho.detach().double()/rho0)**(exponent-1.)
    torch.testing.assert_close(grad.double(), analytic, rtol=3e-6, atol=0.)
    torch.testing.assert_close(murnaghanEOS(rho, rho0, rho0*c*c, exponent), y)
    # Away from rest, including zero and negative density, preserve the old
    # power continuation rather than silently clipping invalid physics.
    far = rho.new_tensor([-1., 0., .25, 2.])*rho0
    torch.testing.assert_close(stiffTaitEOS(far, rho0, c, exponent),
        rho0*c*c/exponent*((far/rho0)**exponent-1), equal_nan=True)


@pytest.mark.skipif(sph.get_torch_precision() != torch.float32,
                    reason='Exact FP32-term accumulation regression; not an exact FP64-sum contract')
@pytest.mark.parametrize('backend', ['warp', 'native'])
@pytest.mark.parametrize('operation', ['pressure', 'diffusion'])
def test_signed_row_retains_small_terms_across_lane_policies(monkeypatch, backend, operation):
    """Cancellation of large terms must not erase intervening small terms."""
    from dataclasses import replace
    from warpSPH.enumTypes import PressureForceScheme, DensityDiffusionScheme
    from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
    from warpSPH.modules.deltaSPH.wp_densityDelta import computeDensityDiffusionDeltaSPH
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', backend)
    dtype = sph.get_torch_precision()
    # This signal fits in double but not in a running FP32 sum. Repeated
    # triples also exercise ragged lane slices and native's strided traversal.
    field = torch.tensor([2.**24, 1., -2.**24], dtype=dtype, device=DEVICE).repeat(101)
    n = len(field)
    positions = field.new_zeros(n, 2); positions[:, 0] = -.25
    r = sph.ParticleState(positions, field.new_ones(n), field.new_ones(n),
        torch.zeros(n, dtype=torch.int32, device=DEVICE), field.new_ones(n))
    q = sph.ParticleState(field.new_zeros(1, 2), field.new_ones(1), field.new_ones(1),
        torch.zeros(1, dtype=torch.int32, device=DEVICE), field.new_ones(1))
    domain = sph.DomainDescription(field.new_full((2,), -2), field.new_full((2,), 2),
                                  torch.zeros(2, dtype=torch.bool, device=DEVICE), 2)
    props = sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,
                                    supportMode=sph.SupportScheme.SuperSymmetric)
    index = torch.arange(n, dtype=sph.get_torch_index_dtype(), device=DEVICE)
    offsets = torch.zeros(1, dtype=sph.get_torch_offset_dtype(), device=DEVICE)
    adj = sph.AdjacencyList(None, index, torch.full((1,), n, dtype=torch.int32, device=DEVICE), offsets, 1, n, numEdges=n)
    pairs = sph.AdjacencyList(None, index, torch.ones(n, dtype=torch.int32, device=DEVICE),
        index.to(offsets.dtype), n, n, numEdges=n)
    pq = replace(q, **{name:getattr(q, name).expand((n,)+getattr(q,name).shape[1:]).contiguous()
                       for name in ('positions','supports','masses','kinds','densities')})
    def evaluate(query, adjacency):
        zero = field.new_zeros(len(query.positions))
        common = dict(queryParticles=query, operationProperties=props, domain=domain,
                      referenceParticles=r, adjacency=adjacency)
        if operation == 'pressure':
            return computePressureSurfaceAwareWarp(**common, pressureTerm=PressureForceScheme.conservative,
                                                     queryPressures=zero, referencePressures=field)
        return computeDensityDiffusionDeltaSPH(**common, densityScheme=DensityDiffusionScheme.densityOnly,
                                               queryField=zero, referenceField=field)
    try:
        setNeighborLanes(1)
        terms = evaluate(pq, pairs).detach().cpu().reshape(n, -1)
        expected = torch.tensor([math.fsum(column) for column in terms.double().T.tolist()],
                                device=DEVICE, dtype=dtype).reshape(1, -1)
        assert bool((expected != 0).any())
        previous = None
        for lanes in ((1,8,32) if backend == 'warp' else (1,)):
            setNeighborLanes(lanes)
            actual = evaluate(q, adj).reshape_as(expected)
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
            if previous is not None:torch.testing.assert_close(actual, previous, rtol=0., atol=0.)
            previous = actual
    finally:
        setNeighborLanes(None)


@pytest.mark.parametrize('backend', ['warp', 'native'])
def test_symmetric_pressure_retains_momentum_balance(monkeypatch, backend):
    from warpSPH.enumTypes import PressureForceScheme
    from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', backend)
    dtype = sph.get_torch_precision()
    pos = torch.tensor([[-.2,-.2],[-.2,.2],[.2,-.2],[.2,.2]], device=DEVICE, dtype=dtype)
    q = sph.ParticleState(pos, pos.new_ones(4), pos.new_full((4,), .1),
        torch.zeros(4, dtype=torch.int32, device=DEVICE), pos.new_ones(4))
    domain = sph.DomainDescription(pos.new_full((2,), -2), pos.new_full((2,), 2),
                                   torch.zeros(2, dtype=torch.bool, device=DEVICE), 2)
    adj = sph.AdjacencyList(None, torch.arange(4, dtype=sph.get_torch_index_dtype(), device=DEVICE).repeat(4),
        torch.full((4,), 4, dtype=torch.int32, device=DEVICE),
        torch.arange(4, dtype=sph.get_torch_offset_dtype(), device=DEVICE)*4, 4, 4, numEdges=16)
    P = pos.new_tensor([1.,2.,3.,4.]).requires_grad_()
    props = sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,
                                    supportMode=sph.SupportScheme.SuperSymmetric)
    # The native contract remains primal-only; Warp also exercises the VJP
    # through wide accumulation and the final cast back to stored precision.
    def force(pressure):
        return computePressureSurfaceAwareWarp(q, props, domain,
            pressureTerm=PressureForceScheme.nonConservative, queryPressures=pressure,
            adjacency=adj)
    F = force(P if backend=='warp' else P.detach())
    tolerance = 3e-6 if dtype == torch.float32 else 3e-12
    torch.testing.assert_close((q.masses[:,None]*F).sum(0), pos.new_zeros(2), rtol=0., atol=tolerance)
    if backend == 'warp':
        vector = torch.tensor([[1.,2.],[3.,-2.],[-1.,4.],[.3,-.8]], dtype=dtype, device=DEVICE)
        grad, = torch.autograd.grad((F*vector).sum(), P)
        # Pressure force is linear in P. Its exact coordinate directional
        # derivatives come from evaluating the unchanged force on basis fields.
        expected = torch.stack([(force(torch.eye(4,dtype=dtype,device=DEVICE)[i])*vector).sum()
                                for i in range(4)])
        torch.testing.assert_close(grad, expected, rtol=tolerance, atol=tolerance)
