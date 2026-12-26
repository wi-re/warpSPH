"""Repeat 2D Brio–Wu with a one-ULP x perturbation at the left fixed strip."""
import argparse
import json
from pathlib import Path

import numpy as np

from nd21_2d_reference import BRIO2D, build, capture, render
from nd21_reference import run


# This mobile particle was selected from the first independent comparison.
# Perturbing before set_fixedbound also changes three parent assignments.
PARTICLE = 17878


def perturb(path, *, keepParents=False):
    source = path.read_text()
    marker = (' if (any(ibound.eq.1)) call set_fixedbound\n' if keepParents
              else ' return\nend subroutine setup')
    if source.count(marker) != 1:
        raise ValueError('Unexpected NDSPMHD v2.1 Brio–Wu setup source')
    update = f' x(1,{PARTICLE}) = nearest(x(1,{PARTICLE}),1.)\n'
    notice = '! Modified by warpSPH on 2026-12-26 for a one-ULP x sensitivity control.\n'
    if keepParents:
        # Save the release's own map before changing the coordinate.
        snapshot = """ open(75,file='parents.bin',access='stream',form='unformatted',status='replace')
 write(75) ireal(1:npart)
 close(75)
"""
        replacement = marker + snapshot + update
    else:
        replacement = update + marker
    path.write_text(notice + source.replace(marker, replacement))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--release', type=Path, required=True,
                        help='Unperturbed release capture, verified before comparing')
    parser.add_argument('--keep-parents', action='store_true',
                        help='Apply the same perturbation after the fixed parents have been selected')
    args = parser.parse_args()
    root = args.exportRoot
    target = 'initialiseND_mhd.f90' if args.keep_parents else 'setup_shockND.f90'
    build(root, args.archives, BRIO2D, True,
          diagnosticHook=lambda src: perturb(src/target, keepParents=args.keep_parents))
    steps = run(root, BRIO2D, binary='2DSPMHD', timeout=600.)
    dumps = capture(root, steps, BRIO2D)
    with np.load(args.release / 'dumps.npz') as release:
        expected = release['x'][0]
        observed = dumps['x'][0]
        changed = np.flatnonzero(observed != expected)
        index = PARTICLE - 1
        if (changed.tolist() != [index] or observed[index] != np.nextafter(expected[index], np.inf)
                or not np.array_equal(dumps['y'][0], release['y'][0])
                or not np.array_equal(dumps['kind'][0], release['kind'][0])):
            raise ValueError('Control changed more than the selected x coordinate')
        metadata = dict(particleFortran=PARTICLE, particlePython=index, originalX=float(expected[index]),
                        perturbedX=float(observed[index]), dx=float(observed[index]-expected[index]))
    metadata['keepParents'] = args.keep_parents
    if args.keep_parents:
        parents = np.fromfile(root / 'parents.bin', dtype='<i4')
        fixed = np.flatnonzero(dumps['kind'][0] == 1)
        if (parents.size != expected.size or np.any(parents[fixed] < 1)
                or np.any(parents[fixed] > len(expected))
                or np.any(dumps['kind'][0, parents[fixed]-1] != 0)):
            raise ValueError('Invalid fixed-parent map')
        metadata['parentFortran'] = dict(zip(map(int, fixed+1), map(int, parents[fixed]), strict=True))
    (root / 'control.json').write_text(json.dumps(metadata, indent=2) + '\n')
    label = 'NDSPMHD 1 ULP, same parents' if args.keep_parents else None
    render(root, BRIO2D, steps, dumps, control=True, label=label)


if __name__ == '__main__':
    main()
