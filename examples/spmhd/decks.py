"""Numerical settings and domains of the five independently supplied v2.1 decks."""
from dataclasses import asdict
from nd21_reference import BRIO, RYU, TOTH, CASES as LINE, SHOCKS, evolvesRatio
from nd21_2d_reference import CASES as PLANE
from warpSPH.configurations.spmhd import SPMHDConfig


def configuration(case, cleanSigma=None):
    if case in PLANE:
        d = PLANE[case]
        lo, hi = d.bounds.tolist()
        return SPMHDConfig(case=d.name, dim=2, xmin=tuple(lo), xmax=tuple(hi),
            psep=d.psep, gamma=1.66666667, courantFactor=d.courant, endTime=d.end,
            outputInterval=d.interval, idivbzero=d.cleaning, cleanSigma=cleanSigma,
            ikernel=3 if d.wave else 0, ihvar=3 if d.wave else 2, imhd=1 if d.wave else 11,
            tolh=1.e-4 if d.wave else .001, alphaUMin=0. if d.wave else 1.,
            alphaBMin=0. if d.wave else .1)
    shock = SHOCKS[case]
    dx, courant = LINE[case]
    left, right, resistivity = {BRIO: (0., 0., .5), RYU: (1.2, 0., 0.),
                                TOTH: (10., -10., .75)}[shock]
    return SPMHDConfig(case=shock.name, dim=1, psep=dx, gamma=shock.gamma,
        xmin=(-.5 - left*shock.end - 6*dx,), xmax=(.5 - right*shock.end + 6*dx,),
        endTime=shock.end, outputInterval=shock.interval, courantFactor=courant,
        backgroundBx=shock.bx, vxLeft=left, vxRight=right, alphaBMin=resistivity,
        iavlimB=2 if shock == RYU else 0, imagforce=5 if case.endswith('-morris') else 2,
        imhd=1 if evolvesRatio(case) else 11, ihvar=3 if shock == TOTH else 2,
        tolh=.001 if shock == RYU else .0001, cleanSigma=cleanSigma)


def settings(case, config):
    record = dict(case=case, config=asdict(config), cleanSigma=config.cleanSigma)
    if case in PLANE:
        record['deck'] = asdict(PLANE[case])
    else:
        record.update(psep=config.psep, courant=config.courantFactor)
    return record
