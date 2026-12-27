"""Static kernel and density fixtures for the periodic Phantom wave prescription."""

from math import pi
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPHCore import get_torch_precision, scalar_t
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.spmhd.density import SPMHDDensity
from warpSPH.modules.spmhd.neighbors import (
    CAPACITY_EXCEEDED, KernelTable, SPMHDNeighbors, kernelValueGradient, makeKernelTable, warpView,
)
from warpSPH.modules.spmhd.rates import launchPhantomViscosityTarget, launchRates
from warpSPH.systems.spmhd import SPMHDUpdate

from test_spmhd_density import _rebuild, _rows, _state


def _config(extents=(1., 1., 1.), tolerance=1.e-6):
    return SPMHDConfig(3, (0., 0., 0.), extents, .125, 5 / 3, .1, .01,
                       hfact=1., tolh=tolerance, maxdensits=50, ikernel=3, ihvar=3,
                       imhd=1, cleanSigma=1.)


def _quintic(q):
    a, b, c = (np.maximum(k - q, 0.) for k in (3., 2., 1.))
    norm = 1. / (120. * 3.1415926536)  # The constant in the pinned physcon.f90.
    return norm * (a**5 - 6. * b**5 + 15. * c**5), -5. * norm * (a**4 - 6. * b**4 + 15. * c**4)


@wp.kernel
def _evaluate(qSquared: wp.array(dtype=scalar_t), table: KernelTable, values: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    w, g = kernelValueGradient(qSquared[i], table)
    values[i, 0] = w
    values[i, 1] = g


def test_volume_m6_kernel_evaluates_exact_radial_polynomials():
    q = np.array([0., .01, .377777, .99999, 1., 1.01, 1.41, 1.99, 2., 2.01, 2.78, 2.99, 3., 3.01])
    qSquared = wp.array(q**2, dtype=scalar_t, device='cpu')
    values = wp.empty((len(q), 2), dtype=scalar_t, device='cpu')
    wp.launch(_evaluate, len(q), inputs=[qSquared, makeKernelTable(3, 3, 'cpu'), values], device='cpu')
    atol = 1.e-14 if scalar_t == wp.float64 else 5.e-7
    np.testing.assert_allclose(values.numpy(), np.column_stack(_quintic(q)), rtol=0., atol=atol)


def test_volume_neighbors_cover_wrapped_short_cells_once():
    extents = (.875, 1., 1.)
    config = _config(extents)
    rng = np.random.default_rng(905)
    points = rng.uniform(0., extents, (48, 3))
    points[0] = [extents[0] + .012, .01, .01]
    points[1] = [extents[0] - .015, .86, .86]
    points[2] = [.017, .02, -1.01]
    supports = rng.uniform(.1, .3, len(points))
    supports[0] = .30
    supports[1] = .13
    positions = torch.tensor(points, dtype=get_torch_precision())
    state, _ = _state(positions, positions.new_tensor(supports / 3.))
    state.supports = 3. * state.smoothingLengths
    neighbors = SPMHDNeighbors(state, config, maxSupport=.32, neighborsPerParticle=len(points) - 1)
    _rebuild(neighbors, state)
    assert neighbors.status.numpy().item() == 0
    width = neighbors.slots.hCell.numpy().item()
    cells = neighbors.slots.numCellsT.numpy()
    assert cells[2] == 3 and extents[2] - (cells[2] - 1) * width < .32
    assert int(points[1, 2] / width) == cells[2] - 2
    delta = points[:, None, :] - points[None, :, :]
    delta -= np.round(delta / extents) * extents
    cutoff = np.maximum(supports[:, None], supports)
    isNeighbor = np.linalg.norm(delta, axis=-1) < cutoff
    np.fill_diagonal(isNeighbor, False)
    assert isNeighbor[0, 1]
    assert _rows(neighbors) == [set(np.flatnonzero(row)) for row in isNeighbor]
    np.testing.assert_array_equal(neighbors.adjacency.numNeighbors.numpy(), isNeighbor.sum(axis=1))


@pytest.mark.parametrize('tolerance', [1.e-4, 1.e-8] if scalar_t == wp.float64 else [1.e-4])
def test_volume_density_grad_h_and_accepted_support(tolerance):
    positions = (torch.arange(8, dtype=get_torch_precision()) + .5) / 8
    positions = torch.cartesian_prod(positions, positions, positions)
    positions[:, 0] += .001 * torch.sin(2. * pi * positions[:, 0])
    state, rates = _state(positions, .15)
    state.supports = 3. * state.smoothingLengths
    state.velocities[:] = .02 * torch.sin(2. * pi * positions)
    config = _config(tolerance=tolerance)
    workspace = SPMHDDensity(state, config, maxSupport=.46, neighborsPerParticle=256)
    workspace.refresh(state, rates)
    assert workspace.status.numpy().item() == workspace.neighbors.status.numpy().item() == 0
    assert workspace.work.sweeps.numpy().item() > 1

    row = 223
    delta = (positions[row] - positions).double().numpy()
    delta -= np.round(delta)
    radius = np.linalg.norm(delta, axis=1)
    jump = (state.velocities[row] - state.velocities).double().numpy()
    mass = float(state.masses[row])
    eps = torch.finfo(positions.dtype).eps
    h = initialH = .15
    for _ in range(config.maxdensits):
        q = radius / h
        weight, slope = _quintic(q)
        rho = mass * weight.sum() / h**3
        derivative = mass * (-q * slope - 3. * weight).sum() / h**4
        rhoH = mass / h**3
        dhdrho = -h / (3. * rhoH)
        omega = 1. - dhdrho * derivative
        proposed = np.clip(h - (rhoH - rho) * dhdrho / omega, .8 * h, 1.2 * h)
        if abs(proposed - h) / initialH < tolerance:
            break
        h = proposed
    else:
        pytest.fail('Independent density solve did not converge')

    rawRate = mass * np.sum(slope * np.einsum('ij,ij->i', jump, delta) / (radius + eps)) / h**4
    finalH = np.cbrt(mass / rho)
    atol = 2.e-13 if scalar_t == wp.float64 else 4.e-6
    assert float(state.smoothingLengths[row]) == pytest.approx(finalH, abs=atol, rel=0.)
    assert float(workspace.phantomEvaluatedH[row]) == pytest.approx(h, abs=atol, rel=0.)
    assert float(state.supports[row]) == pytest.approx(3. * finalH, abs=atol, rel=0.)
    assert float(state.densities[row]) == pytest.approx(rho, abs=atol, rel=0.)
    assert float(1. / state.omega[row]) == pytest.approx(float(np.float32(1. / omega)), abs=atol, rel=0.)
    assert float(rates.drhodt[row]) == pytest.approx(rawRate / omega, abs=atol, rel=0.)
    assert float(rates.dhdt[row]) == pytest.approx((finalH / 3.) * np.float32(-rawRate / (omega * rho)),
                                                  abs=atol, rel=0.)

    supports = np.maximum(state.supports.numpy(), 3. * workspace.phantomEvaluatedH.numpy())
    cutoffs = np.maximum(supports[row], supports)
    expected = set(np.flatnonzero(radius < cutoffs)) - {row}
    assert _rows(workspace.neighbors)[row] == expected


def test_volume_bounded_candidates_preserve_density_and_rates():
    config = _config(tolerance=1.e-8 if scalar_t == wp.float64 else 1.e-4)
    points = (torch.arange(8, dtype=get_torch_precision()) + .5) / 8
    positions = torch.cartesian_prod(points, points, points)
    positions += .002 * torch.sin(2. * pi * positions.roll(1, dims=1))
    results = []
    for useBound in (False, True):
        s, _ = _state(positions, .15)
        s.velocities[:] = .04 * torch.sin(2. * pi * positions)
        s.cleaning[:] = .005 * torch.cos(2. * pi * positions[:, 0])
        s.field = torch.tensor([[.8, .2, .7]], dtype=positions.dtype) + .11 * s.velocities.roll(1, dims=1)
        s.internalEnergies = .7 + positions[:, 1].square()
        s.viscosity = .15 + .5 * positions[:, 0]
        s.resistivity = torch.ones_like(s.cleaning)
        s.kinds = torch.zeros(len(positions), dtype=torch.int32)
        workspace = SPMHDDensity(s, config, maxSupport=.46, neighborsPerParticle=256,
                                 boundedCandidates=useBound)
        rates = SPMHDUpdate.allocate(s)
        workspace.refresh(s, rates)
        assert workspace.status.numpy().item() == workspace.neighbors.status.numpy().item() == 0
        densityRates = rates.drhodt.clone(), rates.dhdt.clone()
        launchPhantomViscosityTarget(s, config, workspace.neighbors, -s.velocities,
                                     rates.drhodt, rates.viscosityTarget, evaluatedH=workspace.phantomEvaluatedH)
        launchRates(s, config, workspace.neighbors, rates)
        rows = _rows(workspace.neighbors)
        results.append(SimpleNamespace(state=s, rates=rates, densityRates=densityRates,
                                       neighbors=workspace.neighbors, rows=rows, evaluatedH=workspace.phantomEvaluatedH,
                                       sweeps=workspace.work.sweeps.numpy().item()))

    ordinary, bounded = results
    assert ordinary.sweeps == bounded.sweeps > 1
    assert torch.equal(ordinary.evaluatedH, bounded.evaluatedH)
    assert all(physical < candidate for physical, candidate in zip(ordinary.rows, bounded.rows, strict=True))
    for name in ('smoothingLengths', 'supports', 'densities', 'omega'):
        assert torch.equal(getattr(ordinary.state, name), getattr(bounded.state, name)), name
    for a, b in zip(ordinary.densityRates, bounded.densityRates, strict=True):
        assert torch.equal(a, b)
    for name in ('dvdt', 'dbdt', 'dudt', 'dphidt', 'drhodt', 'dhdt', 'divergence',
                 'viscosityTarget', 'dtCourant', 'dtForce', 'dtClean'):
        assert torch.equal(getattr(ordinary.rates, name), getattr(bounded.rates, name)), name

    # Ordinary collection is still available for exact-neighbor diagnostics.
    bounded.neighbors.collect(warpView(bounded.state.supports))
    assert all(physical <= candidate for physical, candidate in zip(
        _rows(bounded.neighbors), ordinary.rows, strict=True))


def test_volume_bounded_candidates_report_capacity_overflow():
    positions = torch.tensor([[.3, .3, .3], [.5, .3, .3], [.3, .5, .3], [.3, .3, .5]],
                             dtype=get_torch_precision())
    state, rates = _state(positions, .04)
    workspace = SPMHDDensity(state, _config(), maxSupport=.32, neighborsPerParticle=2,
                             boundedCandidates=True)
    workspace.refresh(state, rates)
    assert workspace.neighbors.status.numpy().item() & CAPACITY_EXCEEDED
