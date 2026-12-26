"""Runtime and setup-dump checks for the local Phantom divergence seed."""
import re

import numpy as np

from seed_controls import seedDecay
from warpSPH.modules.spmhd.neighbors import PHANTOM_PI
from warpSPH.sample.spmhd_phantom import PRESSURE, XMAX, XMIN


def seedRuntimeOptions(sigma, courant):
    """Values that must survive setup and every runtime deck rewrite."""
    return dict(alpha=0., alphamax=0., alphau=0., alphaB=0., beta=0., etamhd=0.,
                hfact=1., tolh=1.e-4, tmax=3., dtmax=.15, nfulldump=1,
                C_cour=courant, C_force=.25, overcleanfac=1., psidecayfac=seedDecay(sigma))


def seedRuntimeDeck(archived, options):
    """Replace exactly one archived assignment for each local runtime value."""
    for key, value in options.items():
        pattern = rf'^([ \t]*{key}[ \t]*=[ \t]*)[^!\s]+'
        archived, count = re.subn(pattern, lambda match: f'{match[1]}{value}', archived, flags=re.M)
        if count != 1:
            raise ValueError(f'Expected one archived assignment for {key}, found {count}')
    return archived


def checkSeedSetup(snapshot, header, nx, options):
    """Verify the raw seed IC. Phantom obtains the SPH density on its first step."""
    gamma = 5./3.
    for key, expected in (('gamma', gamma), ('rhozero', 1.), ('dtmax', options['dtmax'])):
        if header[key] != [expected]:
            raise ValueError(f'Seed setup dump has unexpected {key}: {header[key]}')
    dx = (XMAX[0]-XMIN[0])/nx
    initialH = np.float32(options['hfact']*dx)
    np.testing.assert_array_equal(snapshot['h'], initialH)
    np.testing.assert_array_equal(snapshot['v'], np.broadcast_to((0., 0., .1), snapshot['v'].shape))
    np.testing.assert_array_equal(snapshot['u'], PRESSURE/(gamma-1.))
    np.testing.assert_array_equal(snapshot['psi'], 0.)
    phase = (2.*PHANTOM_PI/(XMAX[0]-XMIN[0]))*(snapshot['x'][:, 0]-XMIN[0])
    np.testing.assert_allclose(snapshot['B'][:, 0], 1.e-4*np.sin(phase), atol=1.e-18, rtol=0.)
    np.testing.assert_array_equal(snapshot['B'][:, 1:], 0.)
