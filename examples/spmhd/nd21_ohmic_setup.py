"""Force-free Ohmic diffusion control on the NDSPMHD v2.1 Alfvén lattice."""
from warpSPH.configurations.spmhdPresets import OHMIC_SETUP, ohmicInputControls, ohmicMetadata


def ohmicSetup(source):
    """Remove the velocity and guide field while preserving the rotating transverse field."""
    initialValues = (' vperp0 = 0.1\n', ' vz0 = 0.1\n', ' bparallel = 1.0\n')
    if any(source.count(marker) != 1 for marker in initialValues):
        raise ValueError('Unexpected release Alfvén setup')
    for marker in initialValues:
        variable, _ = marker.split(' = ')
        source = source.replace(marker, f'{variable} = 0.0\n')
    return '! Modified by warpSPH on 2026-12-26 for a force-free Ohmic diffusion control.\n' + source
