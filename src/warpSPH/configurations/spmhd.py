"""Internal settings for the periodic, fixed-support SPMHD experiment."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SPMHDConfig:
    gamma: float = 5 / 3
    mu: float = 1.0
    # None disables the whole cleaning subsystem. Zero retains wave transport.
    cleaningSigma: float | None = None
    tensileCorrection: float = 0.
    alphaViscosity: float = 0.
    alphaResistivity: float = 0.

    def __post_init__(self):
        if self.tensileCorrection not in (0., 0.5, 1.):
            raise ValueError('tensileCorrection must be 0, 0.5 or 1')
        if not math.isfinite(self.gamma) or self.gamma <= 1:
            raise ValueError('gamma must be finite and greater than one')
        if not math.isfinite(self.mu) or self.mu <= 0:
            raise ValueError('mu must be finite and positive')
        sigma = self.cleaningSigma
        if sigma is not None and (not math.isfinite(sigma) or sigma < 0):
            raise ValueError('cleaningSigma must be finite and nonnegative')
        for name in ('alphaViscosity', 'alphaResistivity'):
            coefficient = getattr(self, name)
            if not math.isfinite(coefficient) or coefficient < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
