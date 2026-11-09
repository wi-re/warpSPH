"""Math helpers subpackage: periodic-boundary position wrapping
(`getPeriodicPositions`), the Perlin/simplex noise generator (`noise.py`,
`noiseFunctions/`), a device-resident linear grid interpolator
(`interpolation.py`, a torch port of scipy's `RegularGridInterpolator`), and a
portable scatter-reduction helper (`scatter.py`) vendored from PyTorch Geometric
so warpSPH doesn't depend on it.
"""

import torch

def getPeriodicPositions(x, domain):
    from warpSPHCore.math.periodic import periodic_positions
    return periodic_positions(x, domain.periodic, domain.min.detach(), domain.max.detach())

from .noise import generateNoise, generateOctaveNoise
from .interpolation import RegularGridInterpolator
from .scatter import scatter_sum, broadcast

__all__ = ['getPeriodicPositions', 'generateNoise', 'generateOctaveNoise', 'RegularGridInterpolator', 'scatter_sum', 'broadcast']