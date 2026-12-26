"""Measure the matched rotor fields, angular momentum and expansion."""
import argparse
import json
from pathlib import Path

import numpy as np

from nd21_2d_reference import GAMMA
from validate_nd21 import load


def fields(dumps):
    """The four quantities shown in the released example's SPLASH setup."""
    soundSpeedSquared = GAMMA*dumps['p']/dumps['rho']
    speedSquared = sum(dumps[k]**2 for k in ('vx', 'vy', 'vz'))
    return dict(density=dumps['rho'], pressure=dumps['p'],
                mach=np.sqrt(speedSquared/soundSpeedSquared),
                magneticPressure=.5*sum(dumps[k]**2 for k in ('Bx', 'By', 'Bz')))


def motion(dumps):
    """Follow the initially rotating disk and measure its surroundings."""
    m = dumps['m']
    # Minimal-image positions relative to the fixed rotation center in the unit box.
    x, y = ((dumps[k] + .5) % 1. - .5 for k in ('x', 'y'))
    disk = x[0]**2 + y[0]**2 <= .1**2
    md = m[:, disk]
    diskMass = md.sum(axis=1)
    xd, yd = x[:, disk], y[:, disk]
    centers = [(q*md).sum(axis=1)/diskMass for q in (xd, yd)]
    widths = [np.sqrt(((q-center[:, None])**2*md).sum(axis=1)/diskMass)
              for q, center in zip((xd, yd), centers, strict=True)]
    lz = m*(x*dumps['vy']-y*dumps['vx'])
    return dict(times=dumps['time'].tolist(), diskParticles=int(disk.sum()),
                diskLz=lz[:, disk].sum(axis=1).tolist(), ambientLz=lz[:, ~disk].sum(axis=1).tolist(),
                diskRmsX=widths[0].tolist(), diskRmsY=widths[1].tolist(),
                diskWidthRatio=(widths[0]/widths[1]).tolist())


def compare(public, output):
    if (not np.array_equal(public['time'], output['time'])
            or public['x'].shape != output['x'].shape):
        raise ValueError('Rotor comparison requires matching output times and particle counts')
    comparison = {}
    left, right = fields(output), fields(public)
    for key, warp in left.items():
        release = right[key]
        delta = warp-release
        comparison[key] = dict(
            rms=np.sqrt(np.mean(delta**2, axis=1)).tolist(),
            peakAbsolute=np.max(np.abs(delta), axis=1).tolist(),
            peakRelease=np.max(np.abs(release), axis=1).tolist())
    return dict(motion=dict(ndspmhd=motion(public), warpSPH=motion(output)),
                fields=comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='Release directory with dumps.npz')
    parser.add_argument('candidate', nargs='?', type=Path, help='Warp directory with dumps.npz')
    args = parser.parse_args()
    public = load(args.reference/'dumps.npz')
    if args.candidate is None:
        result = motion(public)
        destination = args.reference/'rotorMetrics.json'
    else:
        result = compare(public, load(args.candidate/'dumps.npz'))
        destination = args.candidate/'rotorMetrics.json'
    destination.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(destination, flush=True)


if __name__ == '__main__':
    main()
