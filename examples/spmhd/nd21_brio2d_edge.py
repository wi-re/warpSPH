"""Repeat 2D Brio–Wu with a one-ULP x perturbation at the left fixed strip."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from nd21_2d_reference import BRIO2D, build, capture, render
from nd21_reference import run


# Particle 17878 in Fortran is the mobile row with the largest Warp/Fortran
# velocity difference. It starts at x = -0.50229065, next to the fixed strip.
PARTICLE = 17878


def perturb(path):
    source = path.read_text()
    marker = ' return\nend subroutine setup'
    if source.count(marker) != 1:
        raise ValueError('Unexpected NDSPMHD v2.1 Brio–Wu setup source')
    update = f' x(1,{PARTICLE}) = nearest(x(1,{PARTICLE}),1.)\n'
    notice = '! Modified by warpSPH on 2026-12-26 for a one-ULP x sensitivity control.\n'
    path.write_text(notice + source.replace(marker, update + marker))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--release', type=Path, required=True,
                        help='Unperturbed release capture, verified before comparing')
    args = parser.parse_args()
    root = args.exportRoot
    build(root, args.archives, BRIO2D, True)
    perturb(root / 'ndspmhd/src/setup_shockND.f90')
    env = dict(os.environ, NDSPMHD_DIR=str((root / 'ndspmhd').resolve()), SYSTEM='gfortran')
    with (root / 'build.log').open('a') as log:
        subprocess.run(['make', '2D'], cwd=root / BRIO2D.path, env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    shutil.copy2(root / BRIO2D.path / '2DSPMHD', root / '2DSPMHD')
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
    (root / 'control.json').write_text(json.dumps(metadata, indent=2) + '\n')
    render(root, BRIO2D, steps, dumps, control=True)


if __name__ == '__main__':
    main()
