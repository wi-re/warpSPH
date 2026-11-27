"""Returned pressure moment, borrowed-output lifetime and guards on a distributed rigid body."""
import os
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from chain_search import block


def test_single_body_fused_pressure_moment_and_rate_reuse(monkeypatch):
    device = wp.get_device(os.environ.get('FLUXBRIDGE_TEST_DEVICE', 'cpu'))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / 'scripts/bench'))
    from chain_fixtures import action, distributed_fixture

    # Large levers on the faceted body expose loss of group sums on CUDA.
    cells = 16384 if device.is_cuda else 128
    d = distributed_fixture('float32', device, cells, 'w2')
    d.Mu.zero_()
    apply, outputs, _ = action(d, 'delta_sph_rhs')
    acceleration, rate, _, pressure, _, _ = outputs
    apply()
    assert d.status.numpy()[0] == 0
    baseline = pressure.numpy()
    baseline_rate = rate.numpy()
    force = (acceleration.numpy() * d.Mass.numpy()[:, None]).astype(np.float64)
    lever = d.adj.positions.numpy()[:, :2].astype(np.float64) - d.Centers.numpy()[0]
    expected = np.sum(lever[:, 1] * force[:, 0] - lever[:, 0] * force[:, 1])
    assert abs(baseline[0, 2] - expected) <= 1e-5 * (1. + abs(expected))

    # An overlapping live density input must be rejected before output clearing.
    original = d.b.delta_sph_rhs
    def replace_rate(*args, **kwargs):
        kwargs['density_rate'] = d.Rho
        return original(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(d.b, 'delta_sph_rhs', replace_rate)
        with pytest.raises(ValueError, match='overlap'):
            apply()
    np.testing.assert_array_equal(d.Rho.numpy(), 1.)

    with monkeypatch.context() as patch:
        block(patch, device, True)
        apply()
    np.testing.assert_array_equal(pressure.numpy(), baseline)
    np.testing.assert_array_equal(rate.numpy(), baseline_rate)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            apply()
        def rerun():
            wp.capture_launch(capture.graph)
    else:
        rerun = apply
    d.P.fill_(wp.nan)
    rerun()
    assert d.status.numpy()[0] != 0
    for output in outputs:
        assert np.isnan(output.numpy()).all()
    d.P.fill_(.1)
    rerun()
    assert d.status.numpy()[0] == 0
    np.testing.assert_array_equal(pressure.numpy(), baseline)
    np.testing.assert_array_equal(rate.numpy(), baseline_rate)
