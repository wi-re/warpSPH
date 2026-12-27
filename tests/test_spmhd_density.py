"""Static native Warp neighborhood and density fixtures for SPMHD."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPHCore import get_torch_precision
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.adaptiveSupport.residentMonaghan import NOT_CONVERGED
from warpSPH.modules.spmhd.density import SPMHDDensity
from warpSPH.modules.spmhd.neighbors import CAPACITY_EXCEEDED, SPMHDNeighbors, warpView
from warpSPH.utils.cudaGraph import forkedStream


def _state(positions, h):
    n = len(positions)
    real = positions.new_full
    h = real((n,), h) if isinstance(h, float) else h
    fields = SimpleNamespace(
        positions=positions, velocities=positions.new_zeros((n, 3)), supports=2 * h,
        masses=real((n,), 1. / n), densities=real((n,), 1.), smoothingLengths=h,
        omega=real((n,), 1.), cleaning=positions.new_zeros(n), fixedParent=None)
    rates = SimpleNamespace(drhodt=positions.new_zeros(n), dhdt=positions.new_zeros(n))
    return fields, rates


def _config(dim):
    return SPMHDConfig(dim, (-.5,) * dim, (.5,) * dim, .125, 5 / 3, .1, .01,
                       imagforce=6 if dim == 2 else 2)


def _rows(workspace):
    adj = workspace.adjacency
    counts, offsets, indices = (value.numpy() for value in
                                (adj.numNeighbors, adj.neighborOffsets, adj.neighborList))
    return [set(indices[begin:begin+count]) for begin, count in zip(offsets, counts, strict=True)]


def _rebuild(ws, s):
    supports = warpView(s.supports)
    ws.buildGrid(warpView(s.positions), supports)
    ws.collect(supports)


def test_periodic_union_and_capacity_status():
    p = torch.tensor([[-.48, -.48], [.48, -.48], [-.48, .48], [.48, .48], [0., 0.]],
                     dtype=get_torch_precision())
    s, _ = _state(p, p.new_tensor([.035, .01, .01, .01, .02]))
    ws = SPMHDNeighbors(s, _config(2), maxSupport=.09, neighborsPerParticle=4)
    _rebuild(ws, s)
    assert ws.status.numpy().item() == 0
    assert _rows(ws) == [{1, 2, 3}, {0}, {0}, {0}, set()]
    tight = SPMHDNeighbors(s, _config(2), maxSupport=.09, neighborsPerParticle=2)
    _rebuild(tight, s)
    assert tight.status.numpy().item() & CAPACITY_EXCEEDED
    assert len(_rows(tight)[0]) == 2


def test_rectangular_short_end_cell_and_wrapped_query():
    c = replace(_config(2), xmin=(0., 0.), xmax=(1.1547005383803857, 1.999999999994107))
    p = torch.tensor([[.0090211, .00520833], [.02706329, 1.91145833], [.02706329, .4]],
                     dtype=get_torch_precision())
    p[0, 0] += c.xmax[0]  # Core canonicalization must precede the cell lookup.
    s, _ = _state(p, .06045)
    ws = SPMHDNeighbors(s, c, maxSupport=.15, neighborsPerParticle=4)
    _rebuild(ws, s)
    assert ws.status.numpy().item() == 0
    assert _rows(ws) == [{1}, {0}, set()]


def test_periodic_tiny_grid_reaches_each_pair_only_once():
    p = torch.tensor([[-.48, -.48], [.48, -.48], [-.48, .48], [.48, .48]],
                     dtype=get_torch_precision())
    s, _ = _state(p, .08)
    ws = SPMHDNeighbors(s, _config(2), maxSupport=.41, neighborsPerParticle=3)
    _rebuild(ws, s)
    assert ws.status.numpy().item() == 0
    assert _rows(ws) == [set(range(4)) - {i} for i in range(4)]


def test_reflecting_csr_includes_an_own_image():
    p = torch.tensor([[-.46], [-.34], [0.], [.34], [.46]], dtype=get_torch_precision())
    s, _ = _state(p, .13)
    ws = SPMHDNeighbors(s, _config(1), maxSupport=.31, neighborsPerParticle=8)
    _rebuild(ws, s)
    assert ws.status.numpy().item() == 0
    assert _rows(ws) == [{1, 5, 6}, {0, 5}, set(), {4, 14}, {3, 13, 14}]


def _cubic(q2):
    base = min(int(q2 * 1000), 4000)
    high = min(base + 1, 4000)
    q = np.sqrt(np.array([base, high]) * .001)
    a, b = np.maximum(1 - q, 0.), np.maximum(2 - q, 0.)
    weight = .25 * (b**3 - 4 * a**3)
    gradient = -.75 * (b**2 - 4 * a**2)
    fraction = (q2 - .001 * base) * 1000
    norm = 10. / (7. * 3.141592653589)
    return norm * (weight[0] + fraction * (weight[1] - weight[0])), norm * (
        gradient[0] + fraction * (gradient[1] - gradient[0]))


def test_density_reconverges_with_two_dimensional_grad_h():
    q = (torch.arange(8, dtype=get_torch_precision()) + .5) / 8 - .5
    p = torch.cartesian_prod(q, q)
    s, out = _state(p, .18)
    s.velocities[:, :2] = 0.2 * p
    ws = SPMHDDensity(s, _config(2), maxSupport=.42)
    ws.refresh(s, out)
    assert ws.work.sweeps.numpy().item() > 1
    assert ws.status.numpy().item() == ws.neighbors.status.numpy().item() == 0
    i = 27
    rho = dwdh = raw = 0.
    h = float(s.smoothingLengths[i])
    eps = torch.finfo(p.dtype).eps
    for j in range(len(p)):
        dx = (p[i] - p[j]).double().numpy()
        dx -= np.round(dx)
        r = np.linalg.norm(dx)
        w, g = _cubic((r / h)**2)
        w, g = w / h**2, g / h**3
        mass = float(s.masses[j])
        rho += mass * w
        dwdh += mass * (-r * g - 2 * w) / h
        raw += mass * g * ((s.velocities[i, :2] - s.velocities[j, :2]).double().numpy() @ dx) / (r + eps)
    omega = 1. + h * dwdh / (2 * rho)
    tol = 2e-13 if p.dtype == torch.float64 else 2e-6
    assert float(s.densities[i]) == pytest.approx(rho, abs=tol)
    assert float(s.omega[i]) == pytest.approx(omega, abs=tol)
    assert float(out.drhodt[i]) == pytest.approx(raw / omega, abs=tol)
    assert float(out.dhdt[i]) == pytest.approx(-h * raw / (2 * rho * omega), abs=tol)


@pytest.mark.parametrize('initialH,maxSupport,maxIterations', [(.18, .42, 1), (.05, .26, 10)])
def test_density_does_not_publish_an_unaccepted_support(initialH, maxSupport, maxIterations):
    q = (torch.arange(8, dtype=get_torch_precision()) + .5) / 8 - .5
    s, out = _state(torch.cartesian_prod(q, q), initialH)
    cfg = replace(_config(2), maxdensits=maxIterations)
    ws = SPMHDDensity(s, cfg, maxSupport=maxSupport)
    ws.refresh(s, out)
    assert ws.neighbors.status.numpy().item() == 0
    assert ws.status.numpy().item() & NOT_CONVERGED
    assert ws.work.sweeps.numpy().item() == 1
    torch.testing.assert_close(s.smoothingLengths, torch.full_like(s.smoothingLengths, initialH), rtol=0., atol=0.)
    torch.testing.assert_close(s.supports, 2 * s.smoothingLengths, rtol=0., atol=0.)
    assert (s.densities > 0.).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='native conditional CUDA graph')
def test_density_cuda_graph_replay_uses_current_support(capture_without_device_gc):
    wp.init()
    q = (torch.arange(8, dtype=get_torch_precision(), device='cuda') + .5) / 8 - .5
    s, out = _state(torch.cartesian_prod(q, q), .15)
    with forkedStream({}, 'density fixture', s.positions.device):
        stream = wp.get_stream(str(s.positions.device))
        ws = SPMHDDensity(s, _config(2), maxSupport=.42)
        ws.refresh(s, out)
        with wp.ScopedCapture(stream=stream, apic=False) as capture:
            ws.refresh(s, out)
        wp.capture_launch(capture.graph, stream=stream)
        assert ws.work.sweeps.numpy().item() == 1
        expected = s.densities.clone()
        s.smoothingLengths.fill_(.18)
        wp.capture_launch(capture.graph, stream=stream)
        assert ws.status.numpy().item() == ws.neighbors.status.numpy().item() == 0
        assert ws.work.sweeps.numpy().item() > 1
        torch.testing.assert_close(s.densities, expected, rtol=4e-4, atol=0.)


def test_native_psi_reset_only_on_partial_density_rows():
    q = (torch.arange(8, dtype=get_torch_precision()) + .5) / 8 - .5
    p = torch.cartesian_prod(q, q)
    config = replace(_config(2), idivbzero=2)
    s, out = _state(p, .15)
    native = SPMHDDensity(s, config, maxSupport=.42)
    native.refresh(s, out)
    s.cleaning.fill_(1.)
    s.smoothingLengths[11] *= 1.15
    native.refresh(s, out)
    assert native.work.sweeps.numpy().item() > 1
    assert torch.where(s.cleaning == 0.)[0].tolist() == [11]
