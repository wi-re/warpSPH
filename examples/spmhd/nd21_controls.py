"""Score the matched inflow pairs against the checked SPLASH Riemann profiles."""
import argparse
import json
from pathlib import Path

import numpy as np

from nd21_jump import plateauMeans, shockJump, trackShock
from nd21_reference import RYU, TOTH
from nd21_riemann import REVISION, TOLERANCE
from validate_nd21 import GRID, WIDE_GRID, frame, load, spatial


CONTROLS = ('-coarse', '', '-fine', '-half-courant')


def checkedRiemann(root, shock):
    data = load(root / shock.name / 'riemann.npz')
    x = data['x']
    if (data['case'] != shock.name or data['time'] != shock.end or data['gamma'] != shock.gamma
            or data['mu'] != 1. or data['sourceRevision'] != REVISION
            or any(not 0 <= data[k] <= TOLERANCE for k in
                   ('maxJumpResidual', 'maxConservationResidual', 'maxFanResidual'))
            or x[0] > -.49 or x[-1] < .49 or np.any(np.diff(x) < 0.)
            or not all(data[k].shape == x.shape and np.isfinite(data[k]).all() for k in ('x', *shock.fields))):
        raise ValueError(f'Unqualified Riemann comparison for {shock.name}')
    return data


def fastShocks(dumps):
    # The five latest frames keep the two outer shocks well clear of the
    # contact and slow waves. Fit each side's own half-density contour.
    out = {}
    for side, upstream, downstream, search in (
        ('left', (-.49, -.43), (-.30, -.18), (-.49, -.16)),
        ('right', (.43, .49), (.18, .30), (.16, .49)),
    ):
        final = {k: v[-1] for k, v in dumps.items()}
        before, _ = plateauMeans(final, upstream)
        after, scatter = plateauMeans(final, downstream)
        fit = trackShock(dumps['time'][-5:], dumps['x'][-5:], dumps['rho'][-5:],
                         search, .5 * (before['rho'] + after['rho']))
        out[side] = dict(before=before, after=after, scatter=scatter,
                         fittedMass=shockJump(before, after), fitRMS=fit['positionFitRMS'],
                         tracked=shockJump(before, after, speed=fit['speed']))
    return out


def score(root, shock, control, alternative, reference):
    case = shock.name + control + alternative
    folder = root / case
    result = json.loads((folder / 'warp/comparison.json').read_text())
    if result['case'] != case or not result['gates'] or not all(result['gates'].values()):
        raise ValueError(f'{case} must pass the executable comparison first')
    grid = WIDE_GRID if shock == RYU else GRID
    dumps = load(folder / 'warp/dumps.npz')
    if not np.array_equal(dumps['time'], shock.times) or not np.array_equal(dumps['step'], result['steps']['warpSPH']):
        raise ValueError(f'Unexpected output schedule for {case}')
    data = frame(dumps, -1, shock.fields)
    native = frame(load(folder / 'ref/release/dumps.npz'), -1, shock.fields)
    row = dict(case=case, n=result['n'], warpSPH=spatial(data, reference, shock.fields, grid),
               ndspmhd=spatial(native, reference, shock.fields, grid))
    if shock == TOTH:
        delta = np.interp(grid, data['x'], data['By']) - np.interp(grid, reference['x'], reference['By'])
        row['fastShocks'] = fastShocks(dumps)
        row['ByBias'] = [float(delta[(grid >= lo) & (grid <= hi)].mean())
                         for lo, hi in ((-.30, -.18), (.18, .30))]
    return row


def compare(root, shock):
    """The reported physical errors are separate from the executable gates."""
    ideal = checkedRiemann(root, shock)
    switch = '-morris' if shock == RYU else '-direct'
    grid = WIDE_GRID if shock == RYU else GRID
    athena = load(root / shock.name / 'athena/reference.npz')
    historical = load(root / shock.name / 'splash.npz')
    return dict(case=shock.name, source=str(ideal['sourceRevision']), limit=.49 if shock == RYU else .45,
                maxJumpResidual=float(ideal['maxJumpResidual']),
                maxConservationResidual=float(ideal['maxConservationResidual']),
                maxFanResidual=float(ideal['maxFanResidual']),
                athena=spatial(athena, ideal, shock.fields, grid),
                historical=spatial(historical, ideal, shock.fields, grid),
                pairs=[[score(root, shock, control, suffix, ideal) for suffix in ('', switch)]
                       for control in CONTROLS])


def plot(root, results):
    """Show the sensitive parts of both waves with full sampling and no registration."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, gray, green, red, blue = '#132b41', '#50647a', '#00786e', '#b54523', '#294a83'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': gray,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bdccd6', 'xtick.color': gray, 'ytick.color': gray})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.1))
    fig.subplots_adjust(left=.08, right=.97, top=.739, bottom=.123, hspace=.66, wspace=.22)
    fig.text(.08, .936, 'Changing one magnetic term at a time', weight='bold', fontsize=23)
    fig.text(.08, .892, 'NDSPMHD v2.1   /   independent warpSPH trajectories   /   nominal spacing and Courant factor',
             fontsize=12, color=gray)
    handles = [Line2D([], [], color=blue, lw=2, label='SPLASH Riemann solution'),
               Line2D([], [], color=green, lw=2, label='Released settings'),
               Line2D([], [], color=red, lw=1.8, ls='--', label='Single change')]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.07, .843), ncol=3, frameon=False, fontsize=11)
    for row, shock in enumerate((RYU, TOTH)):
        ideal = checkedRiemann(root, shock)
        cases = results[row]['pairs'][1]
        data = [frame(load(root / case['case'] / 'warp/dumps.npz'), -1, shock.fields) for case in cases]
        if shock == RYU:
            labels = ('Ryu–Jones   /   transverse field', 'Ryu–Jones   /   out-of-plane velocity')
            panels = (('By', 'Bᵧ', (-.015, .245), (1.38, 1.64)), ('vz', r'$v_z$', (-.015, .245), (-.10, .64)))
            subtitle = 'Tensor stress → Morris force,   t = 0.2'
        else:
            labels = ('Tóth   /   slow shock', 'Tóth   /   right fast-shock plateau')
            panels = (('By', 'Bᵧ', (-.04, .20), (3.75, 5.59)), ('By', 'Bᵧ', (.18, .30), (5.413, 5.46)))
            subtitle = 'Evolve B/ρ → evolve B,   t = 0.08'
        for ax, label, (key, ylabel, xlim, ylim) in zip(axes[row], labels, panels, strict=True):
            ax.set_title(label, loc='left', pad=26, fontsize=13, weight='bold')
            ax.text(0, 1.04, subtitle, transform=ax.transAxes, color=gray)
            ax.plot(ideal['x'], ideal[key], lw=2, color=blue)
            for profile, color, ls in zip(data, (green, red), ('-', '--'), strict=True):
                ax.plot(profile['x'], profile[key], lw=1.7, color=color, ls=ls)
            ax.set(xlim=xlim, ylim=ylim, xlabel='Position  x', ylabel=ylabel)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(length=3)
            ax.grid(axis='y', color='#e6ecf1')
            ax.set_axisbelow(True)
    fig.text(.08, .038, 'The right plateau uses a magnified vertical scale. The dashed curve overlaps the released result in parts of each panel.',
             color=gray, fontsize=10)
    fig.savefig(root / 'controls.png', dpi=175, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    results = [compare(args.root, shock) for shock in (RYU, TOTH)]
    (args.root / 'physical.json').write_text(json.dumps(results, allow_nan=False, indent=2) + '\n')
    plot(args.root, results)
