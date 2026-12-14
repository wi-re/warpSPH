"""Fluid corrector against an independently observed DualSPHysics dam-break impact."""
import pytest
import torch

from warpSPHCore import get_torch_precision
from warpSPH.modules.dualsphysics.symplectic import correctDensity


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_density_on_lobovsky_impact_step(runtime, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    # Stock 5.4.355 CPU, 5 mm Lobovsky H300, step 6800. Rows 11661 and 11666
    # follow their original particle IDs through both force stages.
    def field(values):
        return torch.tensor(values, dtype=get_torch_precision(), device=device)

    start = field([965.388611, 942.226501])
    mid = field([963.825928, 940.712463])
    rate = field([-78428.4922, -74903.1094])
    dt = 3.8803199036421609e-5
    expected = field([962.345215, 939.319824])
    fluid = torch.zeros(2, dtype=torch.int32, device=device)
    density = correctDensity(start, mid, rate, fluid, dt)
    # Stock stored densities at ~950 kg/m³. Both explicit midpoint
    # errors exceed 0.0001 kg/m³ in this part of the impact.
    torch.testing.assert_close(density, expected, rtol=0, atol=5e-5)
