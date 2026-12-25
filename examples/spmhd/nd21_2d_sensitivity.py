"""Compare the warpSPH separation to a one-ULP velocity change in the Fortran solver."""
import argparse
import json
from pathlib import Path

import numpy as np

from nd21_2d_scores import FIELDS, coarseMap
from validate_nd21 import load


def verifyPerturbation(original, changed):
    for key in ('x', 'y', 'm', 'h', 'rho', 'u', 'p', 'alpha', 'Bx', 'By', 'Bz', 'vx', 'vy', 'vz'):
        expected = original[key][0]
        if key in ('vx', 'vy'):
            expected = np.nextafter(expected, np.copysign(np.inf, expected))
        if not np.array_equal(expected, changed[key][0]):
            raise ValueError(f'Unexpected initial difference in {key}')


def score(original, candidate):
    if not np.array_equal(original['time'], candidate['time']):
        raise ValueError('Public dump times differ')
    rows = []
    for i, t in enumerate(original['time']):
        def frame(data):
            return {k: data[k][i] for k in ('x', 'y', 'm', *FIELDS)}
        ref, test = frame(original), frame(candidate)
        a, b = coarseMap(ref), coarseMap(test)
        fields = {}
        for key in FIELDS:
            err = abs(ref[key]-test[key])
            fields[key] = dict(peak=float(err.max()), mae=float(err.mean()),
                               coarseMAE=float(abs(a[key]-b[key]).mean()))
        delta = np.stack([np.abs(ref[k]-test[k]) for k in ('x', 'y')])
        displacement = np.linalg.norm(np.minimum(delta, 1.-delta), axis=0)
        rows.append(dict(time=float(t), fields=fields, meanDistance=float(displacement.mean()),
                         maxDistance=float(displacement.max())))
    return rows


def plot(root, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from nd21_2d_plot import MUTED, BLUE, COPPER, style
    style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.7))
    fig.subplots_adjust(left=.095, right=.97, bottom=.205, top=.683, wspace=.24)
    fig.text(.063, .889, 'How quickly do particle histories separate?', size=21, weight='bold')
    fig.text(.063, .817, 'Orszag–Tang, 128 × 128   /   both calculations compared with the original Fortran run',
             color=MUTED, size=12)
    for ax, key, title in zip(axes, ('peak', 'coarseMAE'), ('Largest particle difference', 'Mean difference on an 8 × 8 grid')):
        for name, label, color, ls in (('warpSPH', 'warpSPH', BLUE, '-'), ('perturbed', 'Fortran, velocity moved by one ULP', COPPER, '--')):
            rows = data[name]
            values = np.array([row['fields']['rho'][key] for row in rows])
            ax.semilogy([row['time'] for row in rows], np.where(values > 0., values, np.nan),
                        label=label, color=color, ls=ls, lw=1.9)
        ax.set_title(title, loc='left', fontsize=12)
        ax.set(xlabel='Time', xlim=(0., 1.), ylim=(1.e-17, 1.e-1))
        ax.grid(axis='y', color='#e3ebf0')
        ax.set_ylabel('Absolute density difference')
    axes[0].legend(frameon=False, loc='upper left', fontsize=9)
    fig.text(.063, .049, 'One ULP is one representable floating-point step. Both in-plane velocities were perturbed away from zero. '
             'Zero differences are omitted.', color=MUTED)
    fig.savefig(root/'sensitivity.png', dpi=160, facecolor='white')
    plt.close(fig)


def compare(root):
    ref = load(root/'ref/release/dumps.npz')
    changed = load(root/'ulp/dumps.npz')
    verifyPerturbation(ref, changed)
    return dict(warpSPH=score(ref, load(root/'warp/dumps.npz')), perturbed=score(ref, changed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='The morstang folder containing ref, warp and ulp')
    args = parser.parse_args()
    data = compare(args.root)
    (args.root/'sensitivity.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    plot(args.root, data)
