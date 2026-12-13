"""Pressure on two stock dam-break particles using the registered scheme defaults."""
from types import SimpleNamespace

import pytest
import torch

from warpSPH.modules.eos import weaklyCompressibleEOS
from warpSPH.schemes.builder import buildScheme
from warpSPHCore import get_torch_precision


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_lobovsky_impact_pressure(runtime, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    config = buildScheme('DualSPHysics').SimulationConfig()
    config.fluid.restDensity = 1000.
    config.fluid.fixedSoundSpeed = 24.26107945996014
    # Stock 5.4.355 CPU, Lobovsky 5 mm, step 6800 corrector, fluid IDs
    # 11666 and 11673. These are the recorded densities and pressures in Pa.
    rho = torch.tensor([940.7124633789062, 1022.4852294921875],
                       dtype=get_torch_precision(), device=device)
    expected = rho.new_tensor([-29268.0312, 14161.8057])
    pressure = weaklyCompressibleEOS(SimpleNamespace(densities=rho), config)
    torch.testing.assert_close(pressure, expected, rtol=0, atol=0.1)
