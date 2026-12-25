"""Native NDSPMHD v2.1 state and controls for periodic two-dimensional MHD."""
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..modules.spmhd.nd21_2d import ND21Rates2D


# setup_params.pi is deliberately distinct from the kernel module's constant.
SETUP_PI = 3.1415926536
WAVE_ANGLE = 30. * SETUP_PI / 180.
WAVE_DIRECTION = (math.cos(WAVE_ANGLE), math.sin(WAVE_ANGLE))


@dataclass(frozen=True)
class ND21Config2D:
    case: str = 'mstable'
    xmin: tuple[float, float] = (0., 0.)
    xmax: tuple[float, float] = (1. / WAVE_DIRECTION[0], 1. / WAVE_DIRECTION[1])
    psep: float = 0.036084375
    hfact: float = 1.2
    tolh: float = 1e-4
    maxdensits: int = 250
    ikernel: int = 3
    ihvar: int = 3
    gamma: float = 1.66666667
    imhd: int = 1
    imagforce: int = 6
    idivbzero: int = 0
    psidecayfact: float = 0.1
    iav: int = 2
    iavlim: int = 2
    iavlimu: int = 0
    iavlimB: int = 0
    alphaMin: float = 0.1
    alphaUMin: float = 0.
    alphaBMin: float = 0.
    beta: float = 2.
    avdecayconst: float = 0.1
    courantFactor: float = 0.3
    forceFactor: float = 0.25
    outputInterval: float = 0.1
    endTime: float = 5.
    maxSteps: int = 1_000_000
    cleanSigma: float | None = None

    def __post_init__(self):
        if self.ikernel not in (0, 3) or self.ihvar not in (2, 3) or self.imhd not in (1, 11):
            raise ValueError('NDSPMHD 2D requires cubic or quintic, ihvar=2 or 3, and imhd=1 or 11')
        if self.imagforce != 6 or self.idivbzero not in (0, 2):
            raise ValueError('NDSPMHD 2D supports imagforce=6 and idivbzero=0 or 2')
        if self.cleanSigma is not None:
            if self.idivbzero != 0:
                raise ValueError('Constrained cleaning requires idivbzero=0')
            if not math.isfinite(self.cleanSigma) or self.cleanSigma < 0.:
                raise ValueError('Constrained cleaning requires a finite nonnegative cleanSigma')
        if self.iav != 2 or self.iavlim not in (0, 2) or self.iavlimu != 0 or self.iavlimB != 0:
            raise ValueError('NDSPMHD 2D requires iav=2, iavlim=0 or 2, and fixed thermal and magnetic dissipation')
        positive = (self.psep, self.hfact, self.tolh, self.gamma - 1., self.psidecayfact,
                    self.courantFactor, self.forceFactor, self.outputInterval, self.endTime)
        nonnegative = (self.alphaMin, self.alphaUMin, self.alphaBMin, self.beta, self.avdecayconst)
        if (not all(math.isfinite(value) and value > 0. for value in positive)
                or not all(math.isfinite(value) and value >= 0. for value in nonnegative)
                or self.maxdensits < 1 or self.maxSteps < 1):
            raise ValueError('Invalid NDSPMHD density, EOS, dissipation or timestep controls')
        if (len(self.xmin) != 2 or len(self.xmax) != 2
                or not all(math.isfinite(hi - lo) and hi > lo for lo, hi in zip(self.xmin, self.xmax))):
            raise ValueError('NDSPMHD 2D requires ordered finite bounds in both dimensions')


def nd21Config2D(case='mstable'):
    """Return the original v2.1 stable Alfvén-wave or Orszag–Tang deck."""
    if case == 'mstable':
        return ND21Config2D()
    if case == 'morstang':
        return ND21Config2D(case=case, xmin=(-0.5, -0.5), xmax=(0.5, 0.5), psep=0.0078125,
                            tolh=0.001, ikernel=0, ihvar=2, imhd=11,
                            alphaUMin=1., alphaBMin=0.1, outputInterval=0.01, endTime=1.)
    raise ValueError(f'Unknown NDSPMHD v2.1 periodic input {case!r}')


@dataclass(frozen=True)
class ND21State2D:
    """CPU arrays with h, specific thermal energy and native evolved Bevol.

    psi stores the native scalar for the release path or phi=psi/c_h for the
    separate constrained-cleaning control.
    """

    x: torch.Tensor
    v: torch.Tensor
    b: torch.Tensor
    m: torch.Tensor
    rho: torch.Tensor
    h: torch.Tensor
    en: torch.Tensor
    alpha: torch.Tensor
    omega: torch.Tensor
    psi: torch.Tensor

    @property
    def u(self):
        # Both decks select iener=2.
        return self.en

    def pressure(self, config):
        return (config.gamma - 1.) * self.u * self.rho

    def magneticField(self, config):
        return self.b * self.rho[:, None] if config.imhd == 1 else self.b

    @property
    def gradh(self):
        """Native dump convention for the inverse of the density factor."""
        return self.omega.reciprocal()

    def totalSpecificEnergy(self, config):
        return self.u + 0.5 * self.v.square().sum(dim=1) + (
            0.5 * self.magneticField(config).square().sum(dim=1) / self.rho)


@dataclass(frozen=True)
class ND21System2D:
    state: ND21State2D
    rates: 'ND21Rates2D'
    t: float = 0.
    dt: float = 0.
    lastDt: float = 0.
    step: int = 0
    outputIndex: int = 0
    outputDue: bool = True
    finished: bool = False
