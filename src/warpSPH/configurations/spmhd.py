"""Internal settings for the periodic, fixed-support SPMHD experiment."""
from dataclasses import dataclass
import math


RESISTIVITY_SIGNALS = ('fast', 'transverse')


@dataclass(frozen=True)
class SPMHDConfig:
    gamma: float = 5 / 3
    mu: float = 1.0
    # None disables the whole cleaning subsystem. Zero retains wave transport.
    cleaningSigma: float | None = None
    tensileCorrection: float = 0.
    alphaViscosity: float = 0.
    alphaResistivity: float = 0.
    resistivitySignal: str = 'fast'
    # Fixed uniform references for the perturbation stress and its paired budget.
    referencePressure: float = 0.
    referenceField: tuple[float, float, float] = (0., 0., 0.)
    alphaConductivity: float = 0.
    # Optional reference density for the periodic volume experiment, V*=sum(m)/rhoMean.
    volumeDensity: float | None = None
    # Exponent of the common density rescaling. One prescribes total volume.
    volumeExponent: float = 1.

    @property
    def usesReferenceStress(self):
        return self.referencePressure != 0 or any(self.referenceField)

    def __post_init__(self):
        if self.resistivitySignal not in RESISTIVITY_SIGNALS:
            raise ValueError('resistivitySignal must be fast or transverse')
        if self.tensileCorrection not in (0., 0.5, 1.):
            raise ValueError('tensileCorrection must be 0, 0.5 or 1')
        if not math.isfinite(self.gamma) or self.gamma <= 1:
            raise ValueError('gamma must be finite and greater than one')
        if not math.isfinite(self.mu) or self.mu <= 0:
            raise ValueError('mu must be finite and positive')
        sigma = self.cleaningSigma
        if sigma is not None and (not math.isfinite(sigma) or sigma < 0):
            raise ValueError('cleaningSigma must be finite and nonnegative')
        for name in ('alphaViscosity', 'alphaResistivity', 'alphaConductivity'):
            coefficient = getattr(self, name)
            if not math.isfinite(coefficient) or coefficient < 0:
                raise ValueError(f'{name} must be finite and nonnegative')

        if not math.isfinite(self.referencePressure) or self.referencePressure < 0:
            raise ValueError('referencePressure must be finite and nonnegative')
        if (not isinstance(self.referenceField, tuple) or len(self.referenceField) != 3
                or not all(math.isfinite(component) for component in self.referenceField)):
            raise ValueError('referenceField must be a tuple of three finite components')
        if self.usesReferenceStress and self.tensileCorrection != 0:
            raise ValueError('Reference stress requires zero tensileCorrection to preserve linear momentum and shifted energy')
        if not math.isfinite(self.volumeExponent) or not 0 < self.volumeExponent <= 1:
            raise ValueError('volumeExponent must be finite and in (0, 1]')
        if self.volumeDensity is None and self.volumeExponent != 1.:
            raise ValueError('Changing volumeExponent requires volumeDensity')
        if self.volumeDensity is not None:
            if not math.isfinite(self.volumeDensity) or self.volumeDensity <= 0:
                raise ValueError('volumeDensity must be finite and positive')
            if (self.usesReferenceStress or self.tensileCorrection or self.cleaningSigma is not None
                    or self.alphaViscosity or self.alphaResistivity or self.alphaConductivity):
                raise ValueError('volumeDensity requires ideal periodic SPMHD without reference stress or tensile subtraction')
