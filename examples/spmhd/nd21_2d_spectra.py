"""Offline, shell-integrated fluctuations for the matched periodic vortex."""
import argparse
import json
from pathlib import Path

import numpy as np

from warpSPH.utils.turbulence import spectra2D

from nd21_2d_scores import FIELDS, coarseMap


def bands(row, size):
    """Use the existing unit-box CIC map and the repository's resolved shell cutoff."""
    grid = coarseMap(row, size)
    velocity = np.stack((grid['vx'], grid['vy']), axis=-1)
    field = np.stack((grid['Bx'], grid['By']), axis=-1)
    fluid = spectra2D(velocity, grid['rho'])
    magnetic = spectra2D(field)
    keep = slice(1, size//4+1)
    return dict(velocity=fluid['velocityEnergy'][keep], magnetic=magnetic['velocityEnergy'][keep],
                density=fluid['densityPower'][keep])


def snapshotSpectra(directory):
    with np.load(directory/'dumps.npz') as data:
        times = data['time']
        indices = [int(np.flatnonzero(times == t).item()) for t in (.5, .75, 1.)]
        snapshots = {str(times[i]): {} for i in indices}
        for key in ('x', 'y', 'm', *FIELDS):
            values = data[key][indices]
            for i, row in zip(indices, values, strict=True):
                snapshots[str(times[i])][key] = row
    return {t: {str(n): bands(row, n) for n in (32, 64)} for t, row in snapshots.items()}


def measure(reference, candidate, ensemble, holdout):
    baseline = snapshotSpectra(reference/'release')
    folders = {f'seed{i}': ensemble/f'seed{i}' for i in range(1, 9)}
    folders.update(holdout=holdout, warpSPH=candidate)
    results = {}
    for name, folder in folders.items():
        member = snapshotSpectra(folder)
        rows = []
        for t, grids in baseline.items():
            for n, fields in grids.items():
                for key, target in fields.items():
                    value = member[t][n][key]
                    if target.sum() <= 0.:
                        raise ValueError(f'Empty reference band for {key}')
                    rows.append(dict(time=float(t), grid=int(n), field=key, shells=value.tolist(),
                                     relativeL1=float(abs(value-target).sum()/target.sum())))
        results[name] = rows
    return dict(reference={t: {n: {k: v.tolist() for k, v in fields.items()}
                               for n, fields in grids.items()} for t, grids in baseline.items()},
                comparisons=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'candidate', 'ensemble', 'holdout', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    result = measure(args.reference, args.candidate, args.ensemble, args.holdout)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for row in result['comparisons']['warpSPH']:
        print(row['time'], row['grid'], row['field'], row['relativeL1'])
