"""Matched NDSPMHD v2.1 and Phantom v1.0 SPMHD presets and their provenance."""
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

import numpy as np

from .spmhd import PHANTOM_SEED_CASES, SPMHDConfig, phantomWaveResolution


GAMMA = 1.66666667

BLAST_PAPER = 'https://users.monash.edu.au/~dprice/pubs/spmhd/TriccoPrice2012.pdf#page=14'

LAYER_INPUT = 'HYDRO/test6-2Dkhinstability/kh.in'
LAYER_SETUP = 'setup_kelvinhelmholtz2D.f90'
KH_BX = .5
CONTACT_BX = 1.5
LAYER_PRESSURE = 2.5
CONTACT_PRESSURE = 1.5
LAYER_INTERFACE = .25


OHMIC_SETUP = 'setup_alfvenwaveND.f90'


SHEET_PAPER = 'https://arxiv.org/pdf/astro-ph/0501557#page=36'
SHEET_SETUP = 'setup_rotor2D_mhd.f90'


@dataclass(frozen=True)
class Shock:
    name: str
    directory: str
    title: str
    psep: float
    courant: float
    gamma: float
    bx: float
    end: float
    interval: float
    imhd: int = 11

    @property
    def path(self):
        return Path('ndspmhd-examples/MHD') / self.directory

    @property
    def times(self):
        return np.arange(round(self.end/self.interval) + 1) * self.interval

    @property
    def fields(self):
        base = ('rho', 'p', 'vx', 'vy', 'By', 'u')
        return base + ('vz', 'Bz') if self.name == 'mshk3' else base


BRIO = Shock('mshk1', 'test1-1.5Dbriowu-shock', 'Brio–Wu', .000705, .3, 2., .75, .1, .01)
RYU = Shock('mshk3', 'test2-1.75Dmhd-shock', 'Ryu–Jones', .001485, .3, 1.666667, .5641896, .2, .01)
TOTH = Shock('mshk7', 'test3-1.5Dtoth-strong-mhdshock', 'Tóth', .005, .2, 1.66666667, 1.410474, .08, .005, 1)

# Retain the original control names for the Brio–Wu fixture.
SHOCKS = {}
LINE = {}
for shock in (BRIO, RYU, TOTH):
    for control, spacing, courant in (('', 1., 1.), ('half-courant', 1., .5), ('coarse', 2., 1.), ('fine', .5, 1.)):
        key = shock.name if not control else control if shock == BRIO else f'{shock.name}-{control}'
        SHOCKS[key] = shock
        LINE[key] = (shock.psep * spacing, shock.courant * courant)


for key in tuple(LINE):
    if SHOCKS[key] != BRIO:
        suffix = '-direct' if SHOCKS[key] == TOTH else '-morris'
        SHOCKS[key + suffix] = SHOCKS[key]
        LINE[key + suffix] = LINE[key]


RESISTIVITY_CONTROLS = {'off': (0., 0), 'fixed': (.5, 0), 's1': (0., 1), 's2': (0., 2), 's3': (0., 3)}
SHOCK_RESISTIVITY = {f'{RYU.name}-ar-{tag}': values for tag, values in RESISTIVITY_CONTROLS.items()}
for key in SHOCK_RESISTIVITY:
    SHOCKS[key] = RYU
    LINE[key] = LINE[RYU.name]


def evolvesRatio(case):
    return SHOCKS[case].imhd == 1 and not case.endswith('-direct')


@dataclass(frozen=True)
class Deck:
    name: str
    psep: float
    end: float
    interval: float
    courant: float = .3
    cleaning: int = 0
    equilibrium: float | None = None
    perturbed: bool = False
    alphaBMin: float | None = None
    iavlimB: int = 0
    contact: bool = False
    layerBx: float = KH_BX
    iavlim: int = 1
    alphaUMin: float = 1.
    unseeded: bool = False
    ohmicEta: float | None = None
    sheetForce: int | None = None

    @property
    def key(self):
        if self.wave:
            return 'mstable'
        return 'mshk1-2d' if self.name == 'mshk1' else self.name

    @property
    def gamma(self):
        if self.blast:
            return 1.4
        return 2. if self.name == 'mshk1' else GAMMA

    @property
    def wave(self):
        return self.name in ('mstable', 'munstable')

    @property
    def blast(self):
        return self.name == 'mblast'

    @property
    def sheet(self):
        return self.name == 'msheet'

    @property
    def loop(self):
        return self.name == 'jadvect'

    @property
    def layer(self):
        return self.name == 'kh'

    @property
    def imagforce(self):
        if self.sheetForce is not None:
            return self.sheetForce
        return {'mshk1': 2, 'mstable': 6, 'munstable': 3,
                'morstang': 6, 'mrotor': 6, 'mblast': 6, 'msheet': 6, 'jadvect': 2, 'kh': 2}[self.name]

    @property
    def template(self):
        return 'mrotor' if self.blast or self.sheet else self.name

    @property
    def path(self):
        if self.layer:
            return Path('ndspmhd-examples') / Path(LAYER_INPUT).parent
        directory = {
            'mshk1': 'test1.1-2Dbriowu-shock', 'mstable': 'test4-2.5Dalfvenwave',
            'morstang': 'test6-2Dorszag-tang-vortex', 'mrotor': 'test5-2Dmhdrotor',
            'jadvect': 'test7-2Dcurrent-loop-advection',
        }['mstable' if self.wave else self.template]
        return Path('ndspmhd-examples/MHD') / directory

    @property
    def times(self):
        return np.arange(round(self.end / self.interval) + 1) * self.interval

    @property
    def evolvesRatio(self):
        return self.wave or self.blast or self.sheet or self.layer or self.name == 'mrotor'

    @property
    def bounds(self):
        if self.sheet:
            return np.array([[0., 0.], [2., 2.]])
        if self.name == 'mshk1':
            return np.array([[-.5-6*self.psep, 0.], [.5+6*self.psep, 24*self.psep]])
        if self.loop:
            return np.array([[-1., -.5], [1., .5]])
        if self.wave:
            angle = 30. * 3.1415926536 / 180.
            return np.array([[0., 0.], [1./np.cos(angle), 1./np.sin(angle)]])
        return np.array([[-.5, -.5], [.5, .5]])


WAVE = Deck('mstable', .036084375, 5., .1)
UNSTABLE = Deck('munstable', WAVE.psep, 3., .1)
VORTEX = Deck('morstang', 1./128, 1., .01)
ROTOR = Deck('mrotor', .005, .15, .01)
SHEET = replace(ROTOR, name='msheet', end=.5, interval=.1, alphaBMin=1., iavlim=2)
LOOP = Deck('jadvect', .02, 10., .1)
BRIO2D = Deck('mshk1', .000705, .08, .01)
KH = Deck('kh', 1./256, 3.5, .035, courant=.4)
LAYER_RESOLUTIONS = (32, 64, 96)
LAYER_END = 6*.035
KH_FIELDS = (('', KH_BX), ('-weak', .05), ('-strong', 1.))


def equilibriumDeck(beta, perturbed, force, *, courant=.3):
    """Create an equilibrium control on the release Alfvén lattice."""
    base = {3: UNSTABLE, 6: WAVE}[force]
    return replace(base, end=.3, interval=.01, courant=courant, equilibrium=beta, perturbed=perturbed)


PLANE = {
    'mshk1-2d': BRIO2D,
    **{f'kh{nx}{tag}': replace(KH, psep=1./nx, end=LAYER_END, layerBx=bx)
       for tag, bx in KH_FIELDS for nx in LAYER_RESOLUTIONS},
    'kh256': replace(KH, end=LAYER_END),
    **{f'kh96{tag}-unseeded': replace(KH, psep=1./96, end=LAYER_END, layerBx=bx, unseeded=True)
       for tag, bx in KH_FIELDS},
    'kh64-half': replace(KH, psep=1./64, end=LAYER_END, courant=.2),
    'kh64-av2': replace(KH, psep=1./64, end=LAYER_END, iavlim=2),
    **{f'contact{nx}{tag}': replace(KH, psep=1./nx, end=LAYER_END, contact=True, alphaUMin=minimum)
       for tag, minimum in (('', 1.), ('-nocond', 0.)) for nx in LAYER_RESOLUTIONS},
    'contact64-half': replace(KH, psep=1./64, end=LAYER_END, courant=.2, contact=True),
    'mrotor': ROTOR,
    **{f'sheet{nx}': replace(SHEET, psep=2./nx) for nx in (32, 64, 128, 256)},
    'sheet64-half': replace(SHEET, psep=2./64, courant=.15),
    **{f'sheet{nx}-long': replace(SHEET, psep=2./nx, end=4., interval=.5) for nx in (32, 64, 128)},
    **{f'sheet{nx}-long-noar': replace(SHEET, psep=2./nx, end=4., interval=.5, alphaBMin=0.)
       for nx in (64, 128)},
    'sheet64-long-noar-half': replace(SHEET, psep=2./64, end=4., interval=.5, alphaBMin=0., courant=.15),
    'sheet64-noar': replace(SHEET, psep=2./64, alphaBMin=0.),
    **{f'blast{nx}': Deck('mblast', 1./nx, .02, .002) for nx in (32, 64, 128)},
    'blast64-half': Deck('mblast', 1./64, .02, .002, courant=.15),
    'jadvect': LOOP,
    'mstable': WAVE,
    **{f'ohmic{nx}-{tag}': replace(WAVE, psep=WAVE.psep*32/nx, end=2., ohmicEta=eta)
       for nx in (16, 32, 64) for tag, eta in (('off', 0.), ('low', .001), ('high', .003))},
    **{f'ohmic{nx}-high-half': replace(WAVE, psep=WAVE.psep*32/nx, end=2., courant=.15, ohmicEta=.003)
       for nx in (32, 64)},
    'munstable': UNSTABLE,
    **{f'{deck.name}-ar-{tag}': replace(deck, end=end, alphaBMin=minimum, iavlimB=switch)
       for deck, end in ((WAVE, WAVE.end), (LOOP, 1.))
       for tag, (minimum, switch) in RESISTIVITY_CONTROLS.items()},
    **{f'eq{tag}-{lattice}-f{force}': equilibriumDeck(beta, lattice == 'perturbed', force)
       for tag, beta in (('10', 10.), ('1', 1.), ('01', .1))
       for lattice in ('ordered', 'perturbed')
       for force in (3, 6)},
    **{f'eq01-perturbed-f{force}-half': equilibriumDeck(.1, True, force, courant=.15)
       for force in (3, 6)},
    'wave16': Deck('mstable', WAVE.psep*2, 5., .1),
    'wave16-half': Deck('mstable', WAVE.psep*2, 5., .1, .15),
    'wave64-period': Deck('mstable', WAVE.psep/2, 1., .1),
    'wave32-period': Deck('mstable', WAVE.psep, 1., .1),
    'wave32-half': Deck('mstable', WAVE.psep, 1., .1, .15),
    'morstang': VORTEX,
    'ot64': Deck('morstang', 1./64, .5, .01),
    'ot16': Deck('morstang', 1./16, .5, .01),
    'ot32': Deck('morstang', 1./32, .5, .01),
    'ot32-psi': Deck('morstang', 1./32, .5, .01, cleaning=2),
    'ot32-half': Deck('morstang', 1./32, .5, .01, .15),
    'ot64-early': Deck('morstang', 1./64, .1, .01),
}

SHEET_STRESS_CASES = (
    'sheet32-long-noar',
    'sheet64-long-f2', 'sheet64-long-noar-f2', 'sheet64-long-noar-half-f2', 'sheet32-long-noar-f2',
)
PLANE['sheet32-long-noar'] = replace(PLANE['sheet32-long'], alphaBMin=0.)
PLANE.update({case: replace(PLANE[case.removesuffix('-f2')], sheetForce=2)
              for case in SHEET_STRESS_CASES[1:]})

for switch in (2, 3):
    for base in ('mstable', 'jadvect'):
        name = f'{base}-ar-s{switch}'
        nominal = PLANE[name]
        PLANE[name+'-half'] = replace(nominal, courant=.5*nominal.courant)
        if nominal.wave:
            PLANE[name+'-coarse'] = replace(nominal, psep=2.*nominal.psep)

def layerMetadata(*, contact, bx, unseeded=False):
    """Describe the fitted release lattice and the prescribed primitive states."""
    return dict(
        numericalDeck=f'NDSPMHD v2.1 {LAYER_INPUT}',
        setup=LAYER_SETUP,
        initialConditions='Pressure-balanced magnetic contact' if contact else 'Release Kelvin–Helmholtz shear layer',
        pressureDensity='Reimpose prescribed gas pressure after summing startup density',
        innerLayer=dict(absYLessThan=LAYER_INTERFACE, rho=2., vx=0. if contact else -.5,
                        Bx=CONTACT_BX if contact else bx, pressure=CONTACT_PRESSURE if contact else LAYER_PRESSURE),
        outerLayer=dict(rho=1., vx=0. if contact else .5, Bx=bx, pressure=LAYER_PRESSURE),
        transverseSeed=None if contact or unseeded else dict(amplitude=.025, halfWidth=.025, waveNumber=6,
                                                            lowerSign=1, upperSign=-1),
        lattice='Equal mass, three independently fill-fitted hexagonal strips in lower, upper, middle order',
        magneticVariable='B/rho',
        imhd=1, iav=2, iavlimu=0, iavlimB=0, alphaBMin=0., iresist=0,
    )


def ohmicInputControls(eta):
    """Check original solver settings and enable explicit physical resistivity for positive eta."""
    if not isfinite(eta) or eta < 0.:
        raise ValueError('Ohmic diffusivity must be finite and nonnegative')
    return (
        ('imhd', 1, 1),
        ('iresist', 0, int(eta > 0.)),
        ('etamhd', .8, eta if eta > 0. else .8),
        ('alphaBmin', 0., 0.),
        ('iavlimB', 0, 0),
    )


def ohmicMetadata(eta):
    settings = {key: value for key, _, value in ohmicInputControls(eta)}
    settings['alphaBMin'] = settings.pop('alphaBmin')
    return dict(
        numericalDeck='NDSPMHD v2.1 mstable',
        setup=OHMIC_SETUP,
        initialConditions='Release oblique Alfvén lattice with zero velocity and zero guide field',
        obliqueMode=dict(angleDegrees=30., wavelength=1., transverseAmplitude=.1, guideField=0.),
        **settings,
    )


def sheetMetadata():
    """Record the paper's initial conditions and the local particle discretization."""
    return dict(
        initialConditions=SHEET_PAPER,
        numericalDeck='NDSPMHD v2.1 mrotor',
        setup=SHEET_SETUP,
        pressureDensity='Reimpose prescribed gas pressure after summing startup density',
        lattice='Uniform equal-mass hexagonal lattice fitted to the periodic square',
        upstream=dict(rho=1., pressure=.1, magneticBeta=.2, By=1.),
        innerLayer=dict(xMin=.5, xMax=1.5, By=-1.),
        transverseSeed=dict(component='vx', amplitude=.1, wavelength=2.),
        magneticVariable='B/rho',
        iresist=0,
    )


def deckMetadata(deck):
    metadata = asdict(deck)
    del metadata['sheetForce']
    if deck.sheetForce is not None:
        metadata['imagforce'] = deck.imagforce
    if not deck.unseeded:
        del metadata['unseeded']
    if deck.equilibrium is None:
        del metadata['equilibrium'], metadata['perturbed']
    if deck.alphaBMin is None:
        del metadata['alphaBMin'], metadata['iavlimB']
    if deck.ohmicEta is None:
        del metadata['ohmicEta']
    else:
        metadata.update(ohmicMetadata(deck.ohmicEta))
    if deck.layer:
        metadata.update(layerMetadata(contact=deck.contact, bx=deck.layerBx, unseeded=deck.unseeded))
    else:
        del metadata['contact'], metadata['layerBx'], metadata['iavlim'], metadata['alphaUMin']
    if deck.sheet:
        metadata.update(sheetMetadata(), iavlim=deck.iavlim, alphaUMin=deck.alphaUMin)
    if deck.blast:
        metadata.update(initialConditions=BLAST_PAPER, numericalDeck='NDSPMHD v2.1 mrotor',
                        pressureDensity='Reimpose prescribed pressure after summing startup density')
    return metadata


# Each archived .in is an independent control. In particular wave22.in
# disables the linear viscosity switch, conductivity and resistivity.
VOLUME = {'fast16': (.5, 1.e-8, 1.), 'fast22': (.5, 1.e-8, 0.), 'fast32': (.5, 1.e-4, 1.),
          'slow16': (2., 1.e-4, 1.), 'slow22': (2., 1.e-4, 1.), 'slow32': (2., 1.e-4, 1.),
          **{f'alfven{nx}': (5., 1.e-4, 1.) for nx in (16, 22, 32)},
          **{case: (3., 1.e-4, 0.) for case in PHANTOM_SEED_CASES}}


def configuration(case, cleanSigma=None):
    if case in VOLUME:
        end, tolerance, alpha = VOLUME[case]
        if case in PHANTOM_SEED_CASES:
            interval = .15
            # Phantom v1.0 disables both the scalar source and its timestep bound
            # at psidecayfac=0. Only the undamped experimental mode bypasses this.
            decay = 0. if cleanSigma is None else cleanSigma
            beta = 0.
        else:
            if cleanSigma is not None:
                raise ValueError('The Phantom release fixes psidecayfac to unity in these inputs')
            interval = 1. if case.startswith('alfven') else end/10.
            cleanSigma = decay = 1.
            beta = 2.
        return SPMHDConfig(case=case, dim=3, xmin=(-1.5, -.75, -.75), xmax=(1.5, .75, .75),
            psep=3./phantomWaveResolution(case), gamma=5./3., endTime=end, outputInterval=interval,
            hfact=1., tolh=tolerance, maxdensits=50, ikernel=3, ihvar=3, imhd=1,
            cleanSigma=cleanSigma, psidecayfact=decay, alphaMin=0., beta=beta,
            alphaMax=alpha, alphaUMin=alpha, alphaBMin=alpha)
    if case in PLANE:
        d = PLANE[case]
        lo, hi = d.bounds.tolist()
        options = {
            'mshk1-2d': dict(fixedX=True, backgroundBx=.75, imagforce=2, alphaBMin=.5),
            'mstable': dict(ikernel=3, ihvar=3, imhd=1, tolh=1.e-4, alphaUMin=0., alphaBMin=0.,
                            imagforce=d.imagforce, equilibriumBeta=d.equilibrium, perturbed=d.perturbed, ohmicEta=d.ohmicEta),
            'morstang': dict(tolh=.001),
            **{key: dict(imhd=1, tolh=.001, alphaBMin=1.) for key in ('mrotor', 'mblast')},
            'msheet': dict(imhd=1, tolh=.001, imagforce=d.imagforce),
            'jadvect': dict(tolh=.001, imagforce=2, iavlimu=1, alphaUMin=0., alphaBMin=0.),
        }
        if d.layer:
            active = dict(ihvar=3, imhd=1, imagforce=2, tolh=.001, alphaMin=0., alphaBMin=0.,
                          iavlim=d.iavlim, alphaUMin=d.alphaUMin, layerBx=d.layerBx, contact=d.contact,
                          unseeded=d.unseeded)
        else:
            active = options[d.key]
        if d.alphaBMin is not None:
            active.update(alphaBMin=d.alphaBMin, iavlimB=d.iavlimB)
        return SPMHDConfig(case=d.key, dim=2, xmin=tuple(lo), xmax=tuple(hi),
            psep=d.psep, gamma=d.gamma, courantFactor=d.courant, endTime=d.end,
            outputInterval=d.interval, idivbzero=d.cleaning, cleanSigma=cleanSigma,
            **active)
    shock = SHOCKS[case]
    dx, courant = LINE[case]
    left, right, resistivity = {BRIO: (0., 0., .5), RYU: (1.2, 0., 0.),
                                TOTH: (10., -10., .75)}[shock]
    resistivity, switch = SHOCK_RESISTIVITY.get(case, (resistivity, 2 if shock == RYU else 0))
    return SPMHDConfig(case=shock.name, dim=1, psep=dx, gamma=shock.gamma,
        xmin=(-.5 - left*shock.end - 6*dx,), xmax=(.5 - right*shock.end + 6*dx,),
        endTime=shock.end, outputInterval=shock.interval, courantFactor=courant,
        backgroundBx=shock.bx, vxLeft=left, vxRight=right, alphaBMin=resistivity,
        iavlimB=switch, imagforce=5 if case.endswith('-morris') else 2,
        imhd=1 if evolvesRatio(case) else 11, ihvar=3 if shock == TOTH else 2,
        tolh=.001 if shock == RYU else .0001, cleanSigma=cleanSigma)


def settings(case, config):
    record = dict(case=case, config=asdict(config), cleanSigma=config.cleanSigma)
    if case in VOLUME:
        record.update(release='Phantom v1.0-20180313', nx=phantomWaveResolution(case), tolv=.01)
    else:
        # Preserve the serialized NDSPMHD v2.1 comparison controls.
        record['config'].pop('alphaMax')
    if config.equilibriumBeta is None:
        record['config'].pop('equilibriumBeta')
        record['config'].pop('perturbed')
    if config.ohmicEta is None:
        record['config'].pop('ohmicEta')
    if not config.unseeded:
        record['config'].pop('unseeded')
    if config.layerBx is None:
        record['config'].pop('layerBx')
        record['config'].pop('contact')
    if case in PLANE:
        record['deck'] = deckMetadata(PLANE[case])
    elif case in LINE:
        record.update(psep=config.psep, courant=config.courantFactor)
    return record


def withCourant(config, courant):
    if courant is None:
        return config
    if not config.phantomSeed or courant not in (.15, .3):
        raise ValueError('Only seed cases support the controlled Courant sweep')
    return replace(config, courantFactor=courant)
