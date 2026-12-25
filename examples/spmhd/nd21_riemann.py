"""Calculate a checked ideal-MHD reference from the 2026 SPLASH Riemann solver.

Use the three pinned SPLASH files under --sourceRoot and the original v2.1
.shk and .in files. Output preserves the two states at each discontinuity.
"""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from nd21_exact import BOUNDS, CASES, DECK_FIELDS, TABLE_FIELDS, _releaseDeck


REVISION = 'af35ff1e5e520101f79c72253d5c4998b5665163'
SOURCE_ROOT = f'https://raw.githubusercontent.com/danieljprice/splash/{REVISION}/src'
SOURCES = {
    'cubicsolve.f90': '4858edaf3721dbe73d9eb38a18d6acc1a8302092c25a8576dff66414183ce560',
    'nonlinsolve.f90': '52e67e4fb23033788fa2fbcf48ee3567e40b3bd133ef826bc95eb770ab6f2536',
    'exact_mhdshock.f90': '8687667ba7aa9149dc98f88a10857d9091f76c8da94086bef320dc752580a5f7',
}
TOLERANCE = 1e-9
FIELDS = ('mass', 'momentumX', 'momentumY', 'momentumZ', 'By', 'Bz', 'energy')
MARKER = 'WARPSPH_RIEMANN_TABLE'
CALLER = f"""program export_riemann
  use mhdshock, only: exact_mhdshock
  implicit none
  real :: t, gamma, xmin, xmax, bx, left(7), right(7)
  real :: x(5000), y(5000), table(5000,10)
  integer :: i, ivar, n, ierr, count
  read(*,*) t, gamma, xmin, xmax, bx
  read(*,*) left
  read(*,*) right
  count = 0
  do ivar = 1, 9
     call exact_mhdshock(ivar,t,gamma,bx,left,right,xmin,xmax,0.,x,y,n,ierr)
     if (ierr /= 0 .or. n < 2 .or. n >= size(x)) error stop 'unresolved MHD Riemann problem'
     if (ivar == 1) then
        count = n
        table(1:n,1) = x(1:n)
     else if (n /= count .or. any(table(1:n,1) /= x(1:n))) then
        error stop 'inconsistent MHD Riemann coordinates between variables'
     endif
     table(1:n,ivar+1) = y(1:n)
  enddo
  print '(A)', '{MARKER}'
  do i = 1, n
     write(*,'(10(ES26.17E3,1X))') table(i,:)
  enddo
end program export_riemann
"""


def _conservedAndFlux(profile):
    rho, p = profile['rho'], profile['p']
    vx, vy, vz = (profile[v] for v in ('vx', 'vy', 'vz'))
    bx, by, bz = (profile[b] for b in ('Bx', 'By', 'Bz'))
    magneticPressure = 0.5 * (bx**2 + by**2 + bz**2)
    energy = rho * (profile['u'] + 0.5 * (vx**2 + vy**2 + vz**2)) + magneticPressure
    totalPressure = p + magneticPressure
    momentumX = rho * vx
    conserved = np.stack((rho, momentumX, rho * vy, rho * vz, by, bz, energy))
    flux = np.stack((momentumX, momentumX * vx + totalPressure - bx**2,
                     momentumX * vy - bx * by, momentumX * vz - bx * bz,
                     vx * by - vy * bx, vx * bz - vz * bx,
                     (energy + totalPressure) * vx - bx * (bx * vx + by * vy + bz * vz)))
    return conserved, flux


def _fanResidual(profile, edges, gamma, time):
    x, rho, p = (profile[k][edges] for k in ('x', 'rho', 'p'))
    bx, by, bz = (profile[k][edges] for k in ('Bx', 'By', 'Bz'))
    sound2 = gamma * p / rho
    alfven2 = bx**2 / rho
    total2 = sound2 + (bx**2 + by**2 + bz**2) / rho
    fast2 = 0.5 * (total2 + np.sqrt(total2**2 - 4. * sound2 * alfven2))
    slow = np.sqrt(sound2 * alfven2 / fast2)
    speed = profile['vx'][edges] - slow
    entropy = p / rho**gamma
    return np.max(np.abs(x / time - speed)), np.max(np.abs(entropy / entropy[0] - 1.))


def validate(table, states, *, case, time, gamma):
    """Check jump conditions, the Tóth fan and all seven conservative balances."""
    if table.ndim != 2 or table.shape[0] < 4 or table.shape[1] != len(TABLE_FIELDS):
        raise ValueError('Unexpected Riemann table shape')
    if not np.isfinite(table).all():
        raise ValueError('Non-finite Riemann table')
    profile = dict(zip(TABLE_FIELDS, table.T, strict=True))
    x, rho, p = (profile[k] for k in ('x', 'rho', 'p'))
    widths = np.diff(x)
    if tuple(x[[0, -1]]) != BOUNDS or (widths < 0.).any():
        raise ValueError('Riemann table must span the ordered physical interval')
    pressureFromU = (gamma - 1.) * rho * profile['u']
    if (rho <= 0.).any() or (p <= 0.).any() or not np.allclose(pressureFromU, p, atol=0., rtol=1e-13):
        raise ValueError('Invalid Riemann equation of state')
    for field in DECK_FIELDS:
        if not np.allclose(profile[field][[0, -1]], states[field], rtol=0., atol=1e-13):
            raise ValueError(f'Riemann far field {field} disagrees with the NDSPMHD deck')
    if (profile['Bx'] != states['Bx'][0]).any():
        raise ValueError('Riemann solution has a varying normal field')

    conserved, flux = _conservedAndFlux(profile)
    difference = np.diff(conserved)
    changing = np.max(np.abs(difference), axis=0) > 1e-10
    jumps = (widths == 0.) & changing
    fan = np.flatnonzero((widths > 0.) & changing)
    expectedJumps = 7 if case == 'mshk3' else 4
    positions = x[:-1][jumps]
    if positions.size != expectedJumps or (np.diff(positions) <= 0.).any():
        raise ValueError(f'Expected {expectedJumps} distinct physical discontinuities in {case}')
    jumpSpeed = positions / time
    fluxLeft, fluxRight = flux[:, :-1][:, jumps], flux[:, 1:][:, jumps]
    fluxScale = np.maximum(1., np.maximum(np.abs(fluxLeft), np.abs(fluxRight)))
    jumpResidual = (fluxRight - fluxLeft - jumpSpeed * difference[:, jumps]) / fluxScale

    massFlux = fluxLeft[0] - jumpSpeed * rho[:-1][jumps]
    entropyChange = np.diff(np.log(p) - gamma * np.log(rho))[jumps]
    contacts = np.abs(massFlux) <= TOLERANCE
    entropyProduction = np.sign(massFlux[~contacts]) * entropyChange[~contacts]
    if np.count_nonzero(contacts) != 1 or (entropyProduction < -TOLERANCE).any():
        raise ValueError('Riemann discontinuities must include one contact and satisfy the entropy inequality')

    fanBounds = np.empty(0)
    fanResidual = np.zeros(2)
    if case == 'mshk7':
        if fan.size < 2 or (np.diff(fan) != 1).any():
            raise ValueError('Expected one resolved slow rarefaction in mshk7')
        fanNodes = slice(fan[0], fan[-1] + 2)
        fanBounds = np.array((x[fanNodes.start], x[fanNodes.stop - 1]))
        fanResidual = np.array(_fanResidual(profile, fanNodes, gamma, time))
    elif fan.size:
        raise ValueError('Expected only discontinuities in mshk3')

    # The smooth Riemann fan uses the native piecewise-linear mesh of SPLASH.
    integral = (0.5 * (conserved[:, :-1] + conserved[:, 1:])) @ widths
    expected = -x[0] * conserved[:, 0] + x[-1] * conserved[:, -1] + time * (flux[:, 0] - flux[:, -1])
    conservationResidual = (integral - expected) / np.maximum(1., np.abs(expected))
    checks = {
        'jump': np.max(np.abs(jumpResidual)),
        'conservation': np.max(np.abs(conservationResidual)),
        'fan': np.max(np.abs(fanResidual)),
    }
    for name, value in checks.items():
        if not np.isfinite(value) or value > TOLERANCE:
            raise ValueError(f'Riemann {name} residual {value:.3g} exceeds {TOLERANCE:g}')
    return dict(profile, jumpLocations=positions, jumpResidual=jumpResidual,
                conservationResidual=conservationResidual, fanBounds=fanBounds,
                fanResidual=fanResidual, conservedFields=np.array(FIELDS), tolerance=TOLERANCE,
                maxJumpResidual=checks['jump'], maxConservationResidual=checks['conservation'],
                maxFanResidual=checks['fan'])


def _controls(states, time, gamma):
    columns = [states[key] for key in DECK_FIELDS if key != 'Bx']
    header = (time, gamma, *BOUNDS, states['Bx'][0])
    return '\n'.join(' '.join(map(str, row)) for row in (header, *zip(*columns, strict=True))) + '\n'


def extract(case, sourceRoot, deck, *, compiler='gfortran'):
    """Build pinned SPLASH in a temporary directory and validate its static result."""
    states, metadata = _releaseDeck(case, deck)
    time, gamma = metadata['time'], metadata['gamma']
    flags = ('-O2', '-fdefault-real-8', '-fdefault-double-8')
    with tempfile.TemporaryDirectory(prefix='warpsph-riemann-') as folder:
        root = Path(folder)
        for name, digest in SOURCES.items():
            contents = (Path(sourceRoot) / name).read_bytes()
            if hashlib.sha256(contents).hexdigest() != digest:
                raise ValueError(f'Unexpected source digest for {name} from {SOURCE_ROOT}')
            (root / name).write_bytes(contents)
        (root / 'export.f90').write_text(CALLER)
        version = subprocess.check_output([compiler, '--version'], text=True, timeout=5.).splitlines()[0]
        subprocess.run([compiler, *flags, *SOURCES, 'export.f90', '-o', 'export'],
                       cwd=root, check=True, timeout=30.)
        result = subprocess.run([str(root / 'export')], input=_controls(states, time, gamma),
                                text=True, capture_output=True, check=True, timeout=30.)
    _, marker, rows = result.stdout.partition(f'{MARKER}\n')
    if not marker:
        raise ValueError('SPLASH exporter did not return a Riemann profile')
    profile = validate(np.loadtxt(rows.splitlines()), states, case=case, time=time, gamma=gamma)
    return dict(profile, **metadata, source=SOURCE_ROOT, sourceRevision=REVISION,
                sourceFiles=np.array(tuple(SOURCES)), sourceSHA256=np.array(tuple(SOURCES.values())),
                sourceCompiler=version, sourceCompilerFlags=np.array(flags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    sourceNames = ', '.join(SOURCES)
    parser.add_argument('--sourceRoot', type=Path, required=True,
                        help=f'Local copies of {sourceNames} from {SOURCE_ROOT}')
    parser.add_argument('--deck', type=Path, required=True, help='Released .shk file beside its .in file')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = extract(args.case, args.sourceRoot, args.deck)
    with args.output.open('xb') as output:
        np.savez(output, **data)
    print(f"{args.case} t={data['time']:g}, {data['x'].size} Riemann vertices in {args.output}")
    print(f"Maximum residuals  jump {data['maxJumpResidual']:.3g}, "
          f"conservation {data['maxConservationResidual']:.3g}, fan {data['maxFanResidual']:.3g}")


if __name__ == '__main__':
    main()
