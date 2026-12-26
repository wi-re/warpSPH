"""Controls for the experimental SPMHD scheme.

Integer choices follow the input switches in NDSPMHD v2.1. Benchmark
sampling and release presets are separate from the numerical controls.
"""
from dataclasses import asdict, dataclass
import math
import re


PHANTOM_SEED_CASES = ("seed16", "seed32")


def spmhdDomain(config, *, device, dtype):
    """Build the release domain, including asymmetric bounds and per-axis periodicity."""
    import torch
    from warpSPHCore import DomainDescription
    return DomainDescription(torch.tensor(config.xmin, device=device, dtype=dtype),
                             torch.tensor(config.xmax, device=device, dtype=dtype),
                             torch.tensor(config.periodic, device=device, dtype=torch.bool), config.dim)


def phantomWaveResolution(case):
    """Extract the longitudinal resolution from a Phantom volume deck name."""
    if case in PHANTOM_SEED_CASES:
        return int(case.removeprefix('seed'))
    match = re.fullmatch(r'(?:fast|slow|alfven)([1-9][0-9]*)', case)
    if match is None or int(match[1]) < 8:
        raise ValueError(f'Unknown Phantom v1.0 wave deck {case}')
    return int(match[1])


@dataclass(frozen=True)
class SPMHDConfig:
    dim: int
    xmin: tuple[float, ...]
    xmax: tuple[float, ...]
    psep: float
    gamma: float
    endTime: float
    outputInterval: float
    case: str = ''
    hfact: float = 1.2
    tolh: float = 1.e-4
    maxdensits: int = 250
    ikernel: int = 0
    ihvar: int = 2
    imhd: int = 11
    imagforce: int = 6
    idivbzero: int = 0
    psidecayfact: float = 0.1
    iav: int = 2
    iavlim: int = 2
    iavlimu: int = 0
    iavlimB: int = 0
    alphaMin: float = 0.1
    alphaUMin: float = 1.
    alphaBMin: float = 0.1
    beta: float = 2.
    avdecayconst: float = 0.1
    courantFactor: float = 0.3
    forceFactor: float = 0.25
    maxSteps: int = 1_000_000
    cleanSigma: float | None = None
    backgroundBx: float = 0.
    vxLeft: float = 0.
    vxRight: float = 0.
    fixedX: bool = False
    alphaMax: float = 1.
    equilibriumBeta: float | None = None
    perturbed: bool = False
    layerBx: float | None = None
    contact: bool = False
    unseeded: bool = False
    ohmicEta: float | None = None

    @property
    def phantom(self):
        return self.dim == 3

    @property
    def phantomSeed(self):
        return self.phantom and self.case in PHANTOM_SEED_CASES

    @property
    def hasFixed(self):
        return self.fixedX or (self.dim == 1 and not self.reflecting)

    @property
    def periodic(self):
        if self.dim == 3:
            return (True, True, True)
        return (not self.fixedX, True) if self.dim == 2 else (False,)

    @property
    def reflecting(self):
        return self.dim == 1 and self.vxLeft == self.vxRight == 0.

    @property
    def radius(self):
        return 3. if self.ikernel == 3 else 2.

    def __post_init__(self):
        if self.dim not in (1, 2, 3) or len(self.xmin) != self.dim or len(self.xmax) != self.dim:
            raise ValueError('SPMHD requires matching one-, two- or three-dimensional bounds')
        if not all(math.isfinite(b-a) and b > a for a, b in zip(self.xmin, self.xmax)):
            raise ValueError('SPMHD requires finite, ordered domain bounds')
        positive = (self.psep, self.gamma-1., self.hfact, self.tolh, self.endTime,
                    self.outputInterval, self.courantFactor, self.forceFactor)
        switches = (self.alphaMin, self.alphaMax, self.alphaBMin, self.alphaUMin, self.beta, self.avdecayconst)
        if self.phantomSeed:
            switches += (self.psidecayfact,)
        else:
            positive += (self.psidecayfact,)
        if (any(not math.isfinite(x) or x <= 0. for x in positive)
                or any(not math.isfinite(x) or x < 0. for x in switches)
                or self.maxSteps < 1 or self.maxdensits < 1):
            raise ValueError('Invalid SPMHD physical or timestep controls')
        if self.ikernel not in (0, 3) or self.ihvar not in (2, 3) or self.imhd not in (1, 11):
            raise ValueError('Unsupported kernel, smoothing length or induction choice')
        if (self.iav != 2 or self.iavlim not in (1, 2) or self.iavlimu not in (0, 1) or self.iavlimB not in (0, 1, 2, 3)
                or (self.iavlimu and self.dim != 2)):
            raise ValueError('Unsupported dissipation switches')
        if self.iavlim == 1 and self.phantom:
            raise ValueError('The NDSPMHD viscosity source is unavailable on Phantom decks')
        if self.fixedX and (self.dim != 2 or self.iavlimu or self.iavlimB
                            or self.idivbzero or self.cleanSigma is not None):
            raise ValueError('Fixed x strips require a 2D slab with fixed conductivity, resistivity and no cleaning')
        if not self.phantom and self.alphaMax != 1.:
            raise ValueError('NDSPMHD uses a fixed viscosity cap of one')
        if self.phantom:
            if self.alphaMin > self.alphaMax:
                raise ValueError('Phantom requires an ordered viscosity range')
            if (self.ikernel, self.ihvar, self.imhd, self.imagforce, self.idivbzero,
                    self.iavlimB, self.hfact) != (3, 3, 1, 6, 0, 0, 1.):
                raise ValueError('3D SPMHD requires the pinned Phantom wave prescription')
            if not self.phantomSeed and self.cleanSigma != 1.:
                raise ValueError('Archived Phantom wave decks require sigma = 1')
        elif self.dim == 1:
            if self.imagforce not in (2, 5) or self.ikernel or self.idivbzero or self.cleanSigma is not None:
                raise ValueError('Shock tubes require a cubic kernel, force 2 or 5 and no cleaning')
        elif self.imagforce not in (2, 3, 6) or self.idivbzero not in (0, 2):
            raise ValueError('Planar decks require force 2, 3 or 6 and cleaning mode 0 or 2')
        if self.equilibriumBeta is not None and (
                self.dim != 2 or self.case != 'mstable' or self.fixedX
                or not math.isfinite(self.equilibriumBeta) or self.equilibriumBeta <= 0.):
            raise ValueError('The periodic planar equilibrium requires a positive plasma beta')
        if self.perturbed and self.equilibriumBeta is None:
            raise ValueError('The alternating column perturbation requires an equilibrium')
        if self.case == 'msheet' and (self.dim != 2 or self.fixedX
                                      or self.xmin != (0., 0.) or self.xmax != (2., 2.)):
            raise ValueError('The double current sheet requires the periodic square [0, 2]²')
        if self.case == 'kh':
            if (self.dim != 2 or self.xmin != (-.5, -.5) or self.xmax != (.5, .5) or self.fixedX
                    or self.layerBx is None or not math.isfinite(self.layerBx) or self.layerBx < 0.):
                raise ValueError('The planar layers require a periodic unit square and a finite layer field')
            if self.contact and self.layerBx != .5:
                raise ValueError('The pressure-balanced contact requires an exterior field of 0.5')
            if self.contact and self.unseeded:
                raise ValueError('The unseeded control requires a shear layer')
        elif self.layerBx is not None or self.contact or self.unseeded:
            raise ValueError('Layer initial conditions require the kh deck')
        if self.ohmicEta is not None and (
                not math.isfinite(self.ohmicEta) or self.ohmicEta < 0.
                or self.case != 'mstable' or self.dim != 2 or self.fixedX
                or (self.ikernel, self.ihvar, self.imhd, self.imagforce) != (3, 3, 1, 6)
                or self.equilibriumBeta is not None or self.cleanSigma is not None or self.idivbzero
                or self.iavlimu or self.iavlimB or self.alphaUMin or self.alphaBMin):
            raise ValueError('Ohmic decay requires the periodic 2D Alfvén deck with isolated physical resistivity')
        if self.cleanSigma is not None and (
                self.idivbzero or not math.isfinite(self.cleanSigma) or self.cleanSigma < 0.):
            raise ValueError('Constrained cleaning requires sigma >= 0 and the native switch off')


def spmhdConfigToDict(config):
    return asdict(config)


def dictToSPMHDConfig(values):
    fields = dict(values)
    for name in ('xmin', 'xmax'):
        fields[name] = tuple(fields[name])
    return SPMHDConfig(**fields)
