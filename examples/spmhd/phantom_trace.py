"""Read-only rate recorder for a copy of the 2018 global-step alfven build."""
import argparse
from pathlib import Path

import numpy as np

CLOCK = ('time', 'dt', 'dtCourant', 'dtForce')
COLUMNS = ('x y z h vx vy vz u qx qy qz phi dvx dvy dvz den dbx dby dbz dphi '
           'alpha alphaTarget gradh divV divB').split()


def instrument(src):
    """Add accepted-row writes to a fresh v1.0-20180313 source tree before make."""
    # dens.F90 saves a different estimate while h is still iterating.
    # Record the operators actually used for cleaning and tensile correction.
    force = src/'src/main/force.F90'
    body = force.read_text()
    declaration = ' public :: force\n'
    # Record the difference operator even when the release disables cleaning.
    source = '          if (maxBevol >= 4 .and. psidecayfac > 0.) then'
    if body.count(declaration) != 1 or body.count(source) != 1 or 'capture_divb' in body:
        raise ValueError('Expected a fresh copy of the pinned MHD force module')
    body = body.replace(declaration, declaration+' real, public, save :: capture_divb(maxp)\n')
    body = body.replace(source, '          capture_divb(i) = fsum(idivBdiffi)*rho1i\n'+source)
    path = src/'src/main/evolve.F90'
    text = path.read_text()
    markers = [' timestepping: do while', '    dt = min(dtforce,dtcourant,dterr,dtmax+epsilon(dtmax),dtprint)',
               ' enddo timestepping', 'end module evolve']
    if any(text.count(m) != 1 for m in markers) or 'capture_wave' in text:
        raise ValueError('Expected a fresh copy of the pinned global timestep driver')
    start, limit, end, module = markers
    text = text.replace(start, """ open(83,file='accepted.bin',access='stream',form='unformatted',status='replace')
 open(84,file='force-divergence.bin',access='stream',form='unformatted',status='replace')
 call capture_wave
""" + start).replace(limit, limit+'\n    call capture_wave').replace(end, end+'\n close(83)\n close(84)')
    text = text.replace(module, """subroutine capture_wave
 use forces, only:capture_divb
 use part, only:divBsymm
 use timestep, only:time,dt,dtcourant,dtforce
 use part, only:npart,xyzh,vxyzu,Bevol,fxyzu,dBevol,alphaind,gradh,divcurlv,divcurlB
 integer :: n
 n = npart
 write(84) capture_divb(:n),real(divBsymm(:n),8)
 write(83) time,dt,dtcourant,dtforce,xyzh(1:4,:n),vxyzu(1:4,:n),Bevol(1:4,:n), &
           fxyzu(1:4,:n),dBevol(1:4,:n),real(alphaind(1:2,:n),8),real(gradh(1,:n),8), &
           real(divcurlv(1,:n),8),real(divcurlB(1,:n),8)
end subroutine capture_wave

""" + module)
    force.write_text('! Modified by warpSPH on 2026-12-26 to record the cleaning operator.\n'+body)
    path.write_text('! Modified by warpSPH on 2026-12-26 to record accepted steps without changing the solver.\n'+text)


def readTrace(path, count):
    """Read GNU Fortran stream data, converting column-major vector blocks to views."""
    width = len(CLOCK) + count*len(COLUMNS)
    data = np.memmap(path, mode='r', dtype='<f8').reshape(-1, width)
    if not np.isfinite(data).all() or len(data) < 2 or not np.all(data[:, 1] > 0):
        raise ValueError('Invalid diagnostic records')
    if data[0, 0] != 0 or not np.array_equal(data[:-1, 0] + data[:-1, 1], data[1:, 0]):
        raise ValueError('Invalid Phantom time sequence')
    result = dict(zip(CLOCK, data[:, :len(CLOCK)].T, strict=True))
    first = len(CLOCK)
    for size in (4, 4, 4, 4, 4, 2, 1, 1, 1):
        start = (first-len(CLOCK))//count
        last = first + size*count
        block = data[:, first:last].reshape(-1, count, size)
        result.update({COLUMNS[start+j]: block[:, :, j] for j in range(size)})
        first = last
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    instrument(parser.parse_args().source)
