"""Independent periodic pair balances, including the intended tensile switch.

The query-wise Antuono switch is not a compatible pressure-work discretization
at mixed pressure signs. Backend parity must preserve that method rather than
mistaking its finite energy defect for accumulation noise.
"""
import math

import pytest
import torch
import warpSPHCore as sph

from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp


@pytest.mark.parametrize('backend', ['warp', 'native'])
@pytest.mark.parametrize('regime', ['positive', 'mixed', 'mixed_surface'])
def test_periodic_pressure_continuity_work(monkeypatch, backend, regime):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS', backend)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = sph.get_torch_precision()
    x = torch.tensor([[-.1, -.05], [.1, .05]], dtype=dtype, device=device)
    mass = x.new_tensor([.8, 1.2])
    rho = x.new_tensor([1.01, 1.005 if regime == 'positive' else .995])
    velocity = x.new_tensor([[.15, -.2], [-.05, .4]])
    support = x.new_full((2,), .8)
    kinds = torch.zeros(2, dtype=torch.int32, device=device)
    state = sph.ParticleState(x, support, mass, kinds, rho)
    domain = sph.DomainDescription(x.new_full((2,), -1), x.new_full((2,), 1),
                                   torch.ones(2, dtype=torch.bool, device=device), 2)
    adjacency = sph.AdjacencyList(None,
        torch.tensor([1, 0], dtype=sph.get_torch_index_dtype(), device=device),
        torch.ones(2, dtype=torch.int32, device=device),
        torch.tensor([0, 1], dtype=sph.get_torch_offset_dtype(), device=device),
        2, 2, numEdges=2)
    properties = sph.OperationProperties(kernel=sph.KernelFunctions.Wendland2,
                                         supportMode=sph.SupportScheme.SuperSymmetric)

    # Differentiate the 2D Wendland C2 polynomial independently of the kernels.
    displacement = x[0].double() - x[1].double()
    radius = displacement.norm()
    h = support[0].double()
    q = radius / h
    gradient = -140 / math.pi / h**3 * q * (1-q)**3 * displacement / radius
    m, r, v = mass.double(), rho.double(), velocity.double()
    pressure = 100 * (rho - 1)
    p = pressure.double()
    relative = ((v[0] - v[1]) * gradient).sum()
    expected_rate = torch.stack((r[0]*m[1]/r[1]*relative,
                                 r[1]*m[0]/r[0]*relative))
    continuity = -rho * sph.warpOperation(state, sph.OperationProperties(
        kernel=sph.KernelFunctions.Wendland2, operation=sph.WarpOperation.Divergence,
        supportMode=sph.SupportScheme.SuperSymmetric,
        operationMode=sph.OperationDirection.AllToAll,
        gradientMode=sph.GradientScheme.Difference), queryValues=velocity,
        domain=domain, adjacency=adjacency, consistentDivergence=False)
    tolerance = 3e-5 if dtype == torch.float32 else 3e-11
    torch.testing.assert_close(continuity.double(), expected_rate,
                               rtol=tolerance, atol=tolerance)
    compression_power = (m * p / r.square() * continuity.double()).sum()
    surface = torch.ones_like(kinds) if regime == 'mixed_surface' else kinds

    for term in (PressureForceScheme.nonConservative, PressureForceScheme.Antuono):
        # The historical enum label nonConservative denotes the p_i+p_j branch.
        acceleration = computePressureSurfaceAwareWarp(state, properties, domain,
            queryPressures=pressure, querySurfaceMask=surface,
            pressureTerm=term, adjacency=adjacency)
        switch = (torch.where((pressure >= 0) | (surface == 1), 1., -1.).double()
                  if term == PressureForceScheme.Antuono else torch.ones_like(r))
        expected_acceleration = torch.stack((
            -m[1]/r.prod()*(p[1]+switch[0]*p[0])*gradient,
            m[0]/r.prod()*(p[0]+switch[1]*p[1])*gradient))
        torch.testing.assert_close(acceleration.double(), expected_acceleration,
                                   rtol=tolerance, atol=tolerance)
        kinetic_power = (m * (v * acceleration.double()).sum(-1)).sum()
        expected_defect = m.prod()/r.prod() * (
            (1-switch[0])*p[0]*(v[0]*gradient).sum()
            + (switch[1]-1)*p[1]*(v[1]*gradient).sum())
        torch.testing.assert_close(kinetic_power + compression_power,
                                   expected_defect, rtol=tolerance, atol=tolerance)
        if term == PressureForceScheme.Antuono and regime == 'mixed':
            assert expected_defect > 1  # finite method defect, not roundoff
        else:
            torch.testing.assert_close(expected_defect, torch.zeros_like(expected_defect),
                                       rtol=0, atol=0)
