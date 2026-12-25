"""State and configuration for the NDSPMHD v2.1 1D Brio–Wu example."""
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

    @property
    def xmin(self):
        return -self.xmax

    @property
    def xmax(self):
        # setup_shockND extends each original half by 3 cubic support radii.
        return 0.5 + 6 * self.psep


@dataclass(frozen=True)
class ND21State:
    """FP64 arrays, with physical h and direct field (imhd=11)."""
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

    @property
    def u(self):
        # iener=2 evolves specific thermal energy.
        return self.en

    @property
    def p(self):
        return (GAMMA - 1) * self.u * self.rho

    @property
    def gradh(self):
        """In the native dumps gradh is the reciprocal of the density factor."""
        return self.omega.reciprocal()

    @property
    def specificEnergy(self):
        return self.u + 0.5 * (self.vx.square() + self.vy.square()) + (
            0.5 * (self.bx.square() + self.by.square()) / self.rho)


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
