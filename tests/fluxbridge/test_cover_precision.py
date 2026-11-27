"""Wall-corrected Barecasco direction at the circular obstacle/free-surface intersection."""
import os

import numpy as np
import pytest
import warp as wp

from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _kernels
from warpSPHBoundaries.validation.disc_directional import disc_cone_gradient


@pytest.mark.parametrize("precision,budget", [("float32", 1e-5), ("float64", 1e-10)])
def test_cover_axis_at_circular_obstacle(precision, budget):
    device = os.environ.get("FLUXBRIDGE_TEST_DEVICE", "cpu")
    kernels = _kernels(precision, ac_step=True, surface_offset=0)
    spacing, support, radius = 1 / 64, 1 / 16, .25
    site = np.array([15, 8]) * spacing
    offsets = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)), axis=-1).reshape(-1, 2) * spacing
    distances = np.linalg.norm(offsets, axis=1)
    points = site + offsets
    active = ((distances > 0) & (distances <= support) &
              (np.linalg.norm(points, axis=1) > radius) & (points[:, 0] >= 13.75 * spacing))
    fluid = -np.sum(offsets[active] / distances[active, None], axis=0).astype(precision)
    cone = np.asarray(disc_cone_gradient([0., 0.], radius, site, support, 128), dtype=precision)
    expected = fluid.astype(float) - (np.pi / 3) * support**3 / spacing**2 * cone.astype(float)
    assert np.linalg.norm(expected) > 1
    expected /= np.linalg.norm(expected)

    real = kernels.real
    axis = wp.empty((1, 2), dtype=real, device=device)
    direction = wp.empty(1, dtype=kernels.vec, device=device)
    use_cone = wp.empty(1, dtype=wp.bool, device=device)
    wp.launch(kernels.cover, 1, inputs=[
        wp.array(fluid[None, :], dtype=real, device=device),
        wp.array([support], dtype=real, device=device),
        wp.array(cone[None, :], dtype=real, device=device),
        wp.full(1, True, dtype=wp.bool, device=device),
        1., spacing, axis, direction, use_cone,
    ], device=device)
    assert use_cone.numpy()[0]
    np.testing.assert_allclose(axis.numpy()[0], expected, rtol=0, atol=budget)
    np.testing.assert_array_equal(direction.numpy()[0], [*axis.numpy()[0], 0.])
