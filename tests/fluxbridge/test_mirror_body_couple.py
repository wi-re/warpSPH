"""Physical pressure and mirror-viscosity loads are separate coupling outputs."""
import os
from pathlib import Path

import numpy as np
import warp as wp


def test_c2_mirror_viscosity_distributed_couple(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / 'scripts/bench'))
    from chain_fixtures import action, distributed_fixture

    device = wp.get_device(os.environ.get('FLUXBRIDGE_TEST_DEVICE', 'cpu'))
    d = distributed_fixture('float32', device, 16384, 'w2')
    # Independent 192-point boundary_oracle integrated over the original FP32
    # coordinates. The 128-point recomputation changes the couple by < 2e-13.
    analytic = -3.6486315607332496
    apply, outputs, _ = action(d, 'viscosity_loads')
    apply()
    assert d.status.numpy()[0] == 0
    force = outputs[0].numpy().astype(np.float64)
    lever = d.adj.positions.numpy()[:, :2].astype(np.float64) - d.Centers.numpy()[0]
    returned = np.sum(lever[:, 1] * force[:, 0] - lever[:, 0] * force[:, 1])
    assert abs(returned - analytic) <= 1e-5 * (1 + abs(analytic))
    standalone = float(outputs[-1].numpy()[0, 2])

    apply, outputs, _ = action(d, 'delta_sph_rhs')
    apply()
    assert d.status.numpy()[0] == 0
    for couple in (standalone, float(outputs[-1].numpy()[0, 2])):
        assert abs(couple - analytic) <= 1e-5 * (1 + abs(analytic))
        assert abs(couple - returned) <= 1e-5 * (1 + abs(returned))
