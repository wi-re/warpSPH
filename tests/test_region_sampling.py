from types import SimpleNamespace

import pytest
import torch

from warpSPH.regions import sampleParticles
from warpSPH.utils import buildDomainDescription


@pytest.fixture
def config():
    domain = buildDomainDescription(2.0, 2, False, 'cpu', torch.float32)
    return SimpleNamespace(domain=domain, targetNeighbors=16, dx=1.0)


@pytest.mark.parametrize('filter_particles', [True, False])
def test_region_sampling_mask_gradients_and_full_lattice(config, filter_particles):
    scale = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    calls = []

    def plane(points):
        calls.append(points)
        return scale * points[:, 0].to(torch.float64), torch.ones_like(points)

    particles, mask, distances = sampleParticles(config, None, plane, 2, filter=filter_particles)
    axis = torch.tensor([-1., 0., 1.])
    expected = torch.cartesian_prod(axis, axis)[:, [1, 0]]
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], expected)
    assert particles.positions.data_ptr() != calls[0].data_ptr()
    if filter_particles:
        expected_mask = expected[:, 0] < 0
        torch.testing.assert_close(mask, expected_mask)
        torch.testing.assert_close(particles.positions, expected[expected_mask])
        torch.testing.assert_close(distances, 2. * expected[:, 0].double())
        grad, = torch.autograd.grad(distances[mask].sum(), scale)
        assert grad.item() == -3.
    else:
        assert mask.all() and mask.shape == (9,)
        torch.testing.assert_close(particles.positions, expected)
        assert distances.shape == (9,) and distances.dtype == torch.float32
        assert torch.isposinf(distances).all()
        assert not distances.requires_grad
    assert torch.all(particles.masses == 1.)
    assert torch.all(particles.densities == 1.)


def test_region_sampling_broadcasts_a_single_distance(config):
    def inside(points):
        return torch.tensor([-1.], dtype=torch.float64), torch.zeros_like(points)

    particles, mask, distances = sampleParticles(config, None, inside, 2)
    assert mask.shape == (9,) and mask.all()
    assert particles.positions.shape == (9, 2)
    torch.testing.assert_close(distances, torch.full((9,), -1., dtype=torch.float64))
