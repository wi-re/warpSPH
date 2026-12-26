"""Numerical settings and domains of the NDSPMHD and Phantom release decks."""
from dataclasses import asdict
from nd21_reference import BRIO, RYU, TOTH, CASES as LINE, SHOCKS, SHOCK_RESISTIVITY, evolvesRatio
from nd21_2d_reference import CASES as PLANE, deckMetadata
from warpSPH.configurations.spmhd import PHANTOM_SEED_CASES, SPMHDConfig
from warpSPH.sample.spmhd_phantom import phantomWaveResolution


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
