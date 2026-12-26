"""Setup-only Tricco & Price (2012) blast on the NDSPMHD v2.1 rotor solver deck."""

BLAST_PAPER = 'https://users.monash.edu.au/~dprice/pubs/spmhd/TriccoPrice2012.pdf#page=14'

_SETUP = """subroutine setup
 use dimen_mhd, only:ndim
 use loguns, only:iprint
 use bound, only:xmin,xmax
 use eos, only:gamma
 use options, only:ibound
 use part, only:x,npart,nbpts,ntotal,vel,dens,pmass,uu,Bfield,Bconst,rho
 use setup_params, only:psep
 use uniform_distributions, only:set_uniform_cartesian
 use cons2prim, only:primitive2conservative
 implicit none
 integer :: i
 real, parameter :: blast_radius = 0.125, blast_pressure = 100., ambient_pressure = 1.
 real, parameter :: ambient_density = 1., ambient_bx = 10.
 real :: massp, gam1, pressure

 if (ndim /= 2) error stop 'MHD blast requires two spatial dimensions'
 ibound = 3 ! Periodic in both directions.
 nbpts = 0
 xmin = -0.5
 xmax = 0.5
 call set_uniform_cartesian(2,psep,xmin,xmax)
 ntotal = npart
 massp = ambient_density*product(xmax-xmin)/real(npart)
 gam1 = gamma - 1.

 vel(:,1:npart) = 0.
 dens(1:npart) = ambient_density
 pmass(1:npart) = massp
 Bfield(:,1:npart) = 0.
 Bfield(1,1:npart) = ambient_bx
 do i=1,npart
    pressure = merge(blast_pressure,ambient_pressure,dot_product(x(:,i),x(:,i)) < blast_radius**2)
    uu(i) = pressure/(gam1*ambient_density)
 enddo

 ! As in the rotor setup, enforce the prescribed pressures using the
 ! summed density before the release repeats its normal initial conversion.
 call primitive2conservative
 do i=1,npart
    pressure = merge(blast_pressure,ambient_pressure,dot_product(x(:,i),x(:,i)) < blast_radius**2)
    uu(i) = pressure/(gam1*rho(i))
 enddo
 Bconst = 0.
 Bconst(1) = ambient_bx
 write(iprint,*) '2D magnetized blast: Tricco and Price (2012) section 5.4.1 initial conditions'
end subroutine setup

"""


def blastSetup(source):
    """Replace only the archived rotor setup, retaining its license and restart hook."""
    start = 'subroutine setup\n'
    stop = '! use this routine to modify the dump upon code restart'
    if source.count(start) != 1 or source.count(stop) != 1 or 'two dimensional mhd rotor problem' not in source:
        raise ValueError('Unexpected rotor setup source')
    header, body = source.split(start)
    license, _ = header.split('\n!!', 1)
    _, restart = body.split(stop)
    return (license + '\n! Modified by warpSPH on 2026-12-26 for the planar MHD blast.\n\n'
            + _SETUP + stop + restart)
