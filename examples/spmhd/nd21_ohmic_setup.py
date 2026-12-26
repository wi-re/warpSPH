"""Force-free Ohmic diffusion control on the NDSPMHD v2.1 Alfvén lattice."""
from math import isfinite

OHMIC_SETUP = 'setup_alfvenwaveND.f90'


def ohmicSetup(source):
    """Remove the velocity and guide field while preserving the rotating transverse field."""
    initialValues = (' vperp0 = 0.1\n', ' vz0 = 0.1\n', ' bparallel = 1.0\n')
    if any(source.count(marker) != 1 for marker in initialValues):
        raise ValueError('Unexpected release Alfvén setup')
    for marker in initialValues:
        variable, _ = marker.split(' = ')
        source = source.replace(marker, f'{variable} = 0.0\n')
    return '! Modified by warpSPH on 2026-12-26 for a force-free Ohmic diffusion control.\n' + source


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
