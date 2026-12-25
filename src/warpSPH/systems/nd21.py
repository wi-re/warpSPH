"""State and configuration for the NDSPMHD v2.1 1D shock examples."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..modules.spmhd.nd21 import ND21Rates


GAMMA = 2.
BACKGROUND_BX = 0.75
ALPHA_MIN = 0.1
ALPHA_U = 1.
ALPHA_B = 0.5


@dataclass(frozen=True)
class ND21Config:
    psep: float = 0.000705
    hfact: float = 1.2
    tolh: float = 1e-4
    maxdensits: int = 250
    courantFactor: float = 0.3
    forceFactor: float = 0.25
    outputInterval: float = 0.01
    endTime: float = 0.1
    maxSteps: int = 1_000_000
    gamma: float = GAMMA
    backgroundBx: float = BACKGROUND_BX
    imhd: int = 11
    ihvar: int = 2
    alphaBMin: float = ALPHA_B
    iavlimB: int = 0
    vxLeft: float = 0.
    vxRight: float = 0.
    imagforce: int = 2

    @property
    def reflecting(self):
        return self.vxLeft == self.vxRight == 0.

    @property
    def xmin(self):
        # setup_shockND includes the inflow travel through tmax and three
        # additional cubic support radii on each side.
        return -0.5 - max(0., self.vxLeft) * self.endTime - 6 * self.psep

    @property
    def xmax(self):
        return 0.5 - min(0., self.vxRight) * self.endTime + 6 * self.psep


def nd21Config(case='mshk1'):
    """The input controls of the three supplied cubic 1D shock decks."""
    if case == 'mshk1':
        return ND21Config()
    if case == 'mshk3':
        return ND21Config(psep=0.001485, endTime=0.2, maxSteps=100_000_000, tolh=0.001,
                          gamma=1.666667, backgroundBx=0.5641896, vxLeft=1.2,
                          alphaBMin=0., iavlimB=2)
    if case == 'mshk7':
        return ND21Config(psep=0.005, endTime=0.08, outputInterval=0.005, courantFactor=0.2,
                          gamma=1.66666667, backgroundBx=1.410474, vxLeft=10., vxRight=-10.,
                          alphaBMin=0.75, imhd=1, ihvar=3)
    raise ValueError(f'Unknown NDSPMHD v2.1 shock input {case!r}')


@dataclass(frozen=True)
class ND21State:
    """CPU arrays with physical h and native Bevol in bx, by and bz."""
    x: torch.Tensor
    m: torch.Tensor
    rho: torch.Tensor
    h: torch.Tensor
    vx: torch.Tensor
    vy: torch.Tensor
    bx: torch.Tensor
    by: torch.Tensor
    en: torch.Tensor
    alpha: torch.Tensor
    omega: torch.Tensor
    vz: torch.Tensor | None = None
    bz: torch.Tensor | None = None
    alphaB: torch.Tensor | None = None
    fixed: torch.Tensor | None = None
    fixedParent: torch.Tensor | None = None

    def __post_init__(self):
        if self.vz is None:
            object.__setattr__(self, 'vz', torch.zeros_like(self.x))
        if self.bz is None:
            object.__setattr__(self, 'bz', torch.zeros_like(self.x))
        if self.alphaB is None:
            object.__setattr__(self, 'alphaB', torch.full_like(self.x, ALPHA_B))
        if self.fixed is None:
            object.__setattr__(self, 'fixed', torch.zeros_like(self.x, dtype=torch.bool))
        if self.fixedParent is None:
            object.__setattr__(self, 'fixedParent', torch.full_like(self.x, -1, dtype=torch.long))

    @property
    def u(self):
        # iener=2 evolves specific thermal energy.
        return self.en

    def pressure(self, config):
        return (config.gamma - 1) * self.u * self.rho

    @property
    def p(self):
        """Pressure for the default mshk1 input."""
        return self.pressure(ND21Config())

    def magneticField(self, config):
        if config.imhd == 1:
            return self.bx * self.rho, self.by * self.rho, self.bz * self.rho
        return self.bx, self.by, self.bz

    @property
    def gradh(self):
        """In the native dumps gradh is the reciprocal of the density factor."""
        return self.omega.reciprocal()

    def totalSpecificEnergy(self, config):
        bx, by, bz = self.magneticField(config)
        return self.u + 0.5 * (self.vx.square() + self.vy.square() + self.vz.square()) + (
            0.5 * (bx.square() + by.square() + bz.square()) / self.rho)

    @property
    def specificEnergy(self):
        """Specific total energy for the default mshk1 input."""
        return self.totalSpecificEnergy(ND21Config())


@dataclass(frozen=True)
class ND21System:
    state: ND21State
    rates: 'ND21Rates'
    t: float = 0.
    dt: float = 0.
    lastDt: float = 0.
    step: int = 0
    outputIndex: int = 0
    outputDue: bool = True
    finished: bool = False
