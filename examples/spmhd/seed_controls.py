"""Explicit controls and full-dump diagnostics for the longitudinal mode."""
from dataclasses import replace

import numpy as np

from warpSPH.sample.spmhd_phantom import XMIN, XMAX


MODES = {'off': None, 'wave': 0., 'damped': 1.}


def seedSigma(mode):
    """Physical damping. None disables the conjugate pair as well."""
    return MODES[mode]


def seedDecay(sigma):
    """The release skips the entire scalar update at psidecayfac=0."""
    if sigma is None:
        return 0.
    return 1.e-30 if sigma == 0. else sigma


def withCourant(config, courant):
    if courant is None:
        return config
    if not config.phantomSeed or courant not in (.15, .3):
        raise ValueError('Only seed cases support the controlled Courant sweep')
    return replace(config, courantFactor=courant)


def scoreSeed(snapshot):
    """Report signed longitudinal and scalar amplitudes from a full dump."""
    x = snapshot['x']
    if x.ndim == 2:
        x = x[:, 0]
    bx = snapshot['Bx'] if 'Bx' in snapshot else snapshot['B'][:, 0]
    phi = snapshot['psi']
    theta = (2.*np.pi/(XMAX[0]-XMIN[0]))*(x-XMIN[0])
    return dict(time=float(snapshot['time']), BxSin=float(2.*np.mean(bx*np.sin(theta))),
                phiCos=float(2.*np.mean(phi*np.cos(theta))),
                minDensity=float(np.min(snapshot['rho'])), minEnergy=float(np.min(snapshot['u'])))
