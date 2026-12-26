"""Setup-only uniform controls built on the NDSPMHD v2.1 Alfvén lattice."""
import math


def equilibriumOptions(beta, perturbed):
    if not math.isfinite(beta) or beta <= 0.:
        raise ValueError('Plasma beta must be finite and positive')
    return f"{beta:.17g} {'.true.' if perturbed else '.false.'}\n"


def equilibriumSetup(source):
    """Keep the archive's boundary, lattice and mass calculations."""
    markers = (
        ' integer :: i\n',
        ' przero = 0.1\n',
        ' ntotal = npart\n',
        " write(iprint,*) ' wave set: amplitude = ',ampl,' wavelength = ',xlambda,' k = ',wk\n",
        " write(iprint,*) ' alfven speed = ',valfven\n",
    )
    updates = (
        """ integer :: i, nx, config_unit
 real :: plasma_beta
 logical :: perturb_lattice
""",
        """ open(newunit=config_unit,file='equilibrium.in',status='old',action='read')
 read(config_unit,*) plasma_beta, perturb_lattice
 close(config_unit)
 if (.not.(plasma_beta > 0.)) error stop 'invalid equilibrium beta'
 przero = plasma_beta/2.
""",
        """ ! Uniform primitive state before the release's standard density solve.
 vel(:,1:npart) = 0.
 Bfield(:,1:npart) = 0.
 Bfield(1,1:npart) = 1.
 bconst(:) = 0.
 bconst(1) = 1.

 if (perturb_lattice) then
    ! Use the column index of the release's row-major close-packed lattice.
    nx = int(0.999*(xmax(1)-xmin(1))/psep) + 1
    do i=1,npart
       x(1,i) = x(1,i) + 0.01*psep*(-1)**mod(mod(i-1,nx),2)
    enddo
 endif
 ntotal = npart
""",
        " write(iprint,*) ' uniform x-field, plasma beta = ',plasma_beta,' perturbed lattice = ',perturb_lattice\n",
        '',
    )
    if any(source.count(marker) != 1 for marker in markers):
        raise ValueError('Unexpected Alfvén setup source')
    for marker, update in zip(markers, updates, strict=True):
        source = source.replace(marker, update)
    return '! Modified by warpSPH on 2026-12-26 for uniform tensile equilibrium controls.\n' + source
