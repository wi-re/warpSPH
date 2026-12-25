"""Export the historical SPLASH table overlay for either NDSPMHD v2.1 inflow shock.

Supply the upstream Fortran file at SOURCE_URL and the released .shk with its
adjacent .in file. The table uses physical magnetic fields in mu=1 units.
Its rounded wave positions and states are intended for a visual comparison.
"""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


# Last revision of this file before the April 2015 test READMEs.
SOURCE_REVISION = '7dcd4001a5e45149da3c91c399a56b91ccddfa9f'
SOURCE_URL = (
    'https://raw.githubusercontent.com/danieljprice/splash/'
    f'{SOURCE_REVISION}/src/exact_mhdshock.f90'
)
SOURCE_SHA256 = '9e066abb8ab3302482f5405ab1bb95b8cffadd5168e59360023e0a1628e8cede'
CASES = {'mshk3': (3, 0.2, 1.666667, 16), 'mshk7': (7, 0.08, 1.66666667, 12)}
DECK_FIELDS = ('rho', 'p', 'vx', 'vy', 'vz', 'Bx', 'By', 'Bz')
TABLE_FIELDS = ('x', 'rho', 'p', 'vx', 'vy', 'vz', 'By', 'Bz', 'u', 'Bx')
BOUNDS = (-0.5, 0.5)
MARKER = 'WARPSPH_SPLASH_TABLE'
CALLER = f"""program export_table
  use mhdshock, only: exact_mhdshock
  implicit none
  integer :: ishk, iplot, n, ierr, i
  real :: t, gamma, xmin, xmax, x(16), y(16), table(16,10)
  read(*,*) ishk, t, gamma, xmin, xmax
  do iplot = 1, 9
     x = 0.
     call exact_mhdshock(iplot,ishk,t,gamma,xmin,xmax,0.,x,y,n,ierr)
     if (ierr /= 0 .or. n < 1 .or. n > size(x)) error stop 'invalid SPLASH table'
     table(1:n,1) = x(1:n)
     table(1:n,iplot+1) = y(1:n)
  end do
  print '(A)', '{MARKER}'
  do i = 1, n
     write(*,'(10(ES26.17E3,1X))') table(i,:)
  end do
end program export_table
"""


def _deckStates(deck):
    rows = [line.split('!', 1)[0].split() for line in deck.decode().splitlines()]
    rows = [row for row in rows if row]
    if [len(row) for row in rows] != [2, 2, 2, 2, 2, 1, 2, 2]:
        raise ValueError('Expected eight rows in the released NDSPMHD .shk format')
    values = np.array([(float(row[0]), float(row[-1])) for row in rows])
    if not np.isfinite(values).all() or (values[:2] <= 0.).any():
        raise ValueError('Invalid state in NDSPMHD .shk')
    return dict(zip(DECK_FIELDS, values, strict=True))


def _validateTable(table, deck, gamma, count):
    if table.shape != (count, len(TABLE_FIELDS)) or not np.isfinite(table).all():
        raise ValueError('Invalid SPLASH profile shape or state')
    profile = dict(zip(TABLE_FIELDS, table.T, strict=True))
    x = profile['x']
    widths = np.diff(x)
    if tuple(x[[0, -1]]) != BOUNDS or (widths[::2] <= 0.).any() or (widths[1::2] != 0.).any():
        raise ValueError('Expected ordered wave locations with both sides of each jump')
    rho, p, u = profile['rho'], profile['p'], profile['u']
    if (rho <= 0.).any() or (p <= 0.).any() or not np.allclose((gamma - 1.) * rho * u, p, rtol=1e-14, atol=0.):
        raise ValueError('Invalid thermal state in SPLASH profile')
    if (profile['Bx'] != profile['Bx'][0]).any():
        raise ValueError('Nonconstant normal field in SPLASH profile')
    for field in DECK_FIELDS:
        # Legacy transverse field entries were rounded to 4–6 decimals.
        tolerance = 5e-5 if field in ('By', 'Bz') else 5e-7 if field == 'Bx' else 1e-12
        left, right = deck[field]
        if not np.allclose(profile[field][[0, 1, -2, -1]], (left, left, right, right),
                           rtol=0., atol=tolerance):
            raise ValueError(f'SPLASH far field {field} disagrees with the NDSPMHD deck')
    return profile


def _releaseDeck(case, deck):
    _, time, gamma, _ = CASES[case]
    deck = Path(deck)
    deckBytes = deck.read_bytes()
    states = _deckStates(deckBytes)
    inputBytes = deck.with_suffix('.in').read_bytes()
    for key, expected in (('tmax', time), ('gamma', gamma)):
        tokens = re.findall(rf'^\s*{key}\s*=\s*([^\s!]+)', inputBytes.decode(), flags=re.MULTILINE)
        if len(tokens) != 1 or float(tokens[0]) != expected:
            raise ValueError(f'Expected {key}={expected} in the released {case}.in')
    return states, dict(time=time, gamma=gamma, mu=1., case=case,
                        deckSHA256=hashlib.sha256(deckBytes).hexdigest(),
                        inputSHA256=hashlib.sha256(inputBytes).hexdigest())


def extract(case, source, deck, *, compiler='gfortran'):
    """Return the endpoint overlay on [-0.5, 0.5] with source and deck provenance."""
    number, time, gamma, count = CASES[case]
    sourceBytes = Path(source).read_bytes()
    if hashlib.sha256(sourceBytes).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'SPLASH source differs from the historical file at {SOURCE_URL}')
    states, metadata = _releaseDeck(case, deck)
    with tempfile.TemporaryDirectory(prefix='warpsph-splash-') as folder:
        root = Path(folder)
        (root / 'exact.f90').write_bytes(sourceBytes)
        (root / 'export.f90').write_text(CALLER)
        # Evaluate the source literals in binary64, matching the precision of
        # the NDSPMHD validation while retaining SPLASH's original decimal data.
        subprocess.run([compiler, '-fdefault-real-8', 'exact.f90', 'export.f90', '-o', 'export'],
                       cwd=root, check=True, timeout=30.)
        controls = f'{number} {time} {gamma} {BOUNDS[0]} {BOUNDS[1]}\n'
        result = subprocess.run([str(root / 'export')], input=controls, text=True, capture_output=True,
                                check=True, timeout=10.)
    _, marker, rows = result.stdout.partition(f'{MARKER}\n')
    if not marker:
        raise ValueError('SPLASH exporter did not return a profile')
    profile = _validateTable(np.loadtxt(rows.splitlines()), states, gamma, count)
    return dict(profile, **metadata, source=SOURCE_URL,
                sourceRevision=SOURCE_REVISION, sourceSHA256=SOURCE_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--source', type=Path, required=True, help=SOURCE_URL)
    parser.add_argument('--deck', type=Path, required=True, help='Released .shk file, beside its .in file')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = extract(args.case, args.source, args.deck)
    with args.output.open('xb') as output:
        np.savez(output, **data)
    print(f"{args.case} t={data['time']:g}, {data['x'].size} SPLASH vertices in {args.output}")


if __name__ == '__main__':
    main()
