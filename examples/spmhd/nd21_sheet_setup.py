"""Gardiner & Stone (2005) current sheet on the NDSPMHD v2.1 rotor deck."""

SHEET_PAPER = 'https://arxiv.org/pdf/astro-ph/0501557#page=36'
SHEET_SETUP = 'setup_rotor2D_mhd.f90'

_SETUP = """subroutine setup
 use dimen_mhd, only:ndim
 use loguns, only:iprint
 use bound, only:xmin,xmax
 use eos, only:gamma
 use options, only:ibound
 use part, only:x,npart,nbpts,ntotal,vel,dens,pmass,uu,Bfield,Bconst,rho
 use setup_params, only:psep,pi
 use uniform_distributions, only:set_uniform_cartesian
 use cons2prim, only:primitive2conservative
 implicit none
 integer :: i
 real, parameter :: gas_pressure = 0.1, reference_density = 1.
 real, parameter :: upstream_field = 1., seed_speed = 0.1
 real :: massp, gam1

 if (ndim /= 2) error stop 'MHD current sheet requires two spatial dimensions'
 ibound = 3
 nbpts = 0
 xmin = 0.
 xmax = 2.
 call set_uniform_cartesian(2,psep,xmin,xmax,fill=.true.)
 ntotal = npart
 massp = reference_density*product(xmax-xmin)/real(npart)
 gam1 = gamma - 1.

 dens(1:npart) = reference_density
 pmass(1:npart) = massp
 vel(:,1:npart) = 0.
 Bfield(:,1:npart) = 0.
 Bconst = 0.
 do i=1,npart
    vel(1,i) = seed_speed*sin(pi*x(2,i))
    Bfield(2,i) = merge(-upstream_field,upstream_field,x(1,i) >= 0.5 .and. x(1,i) <= 1.5)
 enddo
 uu(1:npart) = gas_pressure/(gam1*reference_density)

 ! Preserve the prescribed gas pressure through the release density startup.
 call primitive2conservative
 uu(1:npart) = gas_pressure/(gam1*rho(1:npart))
 write(iprint,*) '2D magnetic current sheet: Gardiner and Stone (2005) section 5.5 initial conditions'
end subroutine setup

"""


def sheetSetup(source):
    """Replace only the rotor initializer, retaining the license and restart hook."""
    start = 'subroutine setup\n'
    stop = '! use this routine to modify the dump upon code restart'
    if source.count(start) != 1 or source.count(stop) != 1 or 'two dimensional mhd rotor problem' not in source:
        raise ValueError('Unexpected rotor setup source')
    header, body = source.split(start)
    license, _ = header.split('\n!!', 1)
    _, restart = body.split(stop)
    return (license + '\n! Modified by warpSPH on 2026-12-26 for the planar magnetic current sheet.\n\n'
            + _SETUP + stop + restart)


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
