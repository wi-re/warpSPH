"""Make a static comparison plate from a validated pair. Run videos use VisPy."""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_nd21 import load
from nd21_reference import SHOCKS


def plot(reference, candidate, target, athena=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    report = json.loads((candidate / 'comparison.json').read_text())
    shock = SHOCKS[report['case']]
    title = shock.title + (' (direct B)' if report['case'].endswith('-direct') else '')
    if report['case'].endswith('-morris'):
        title += ' (Morris force)'
    original = load(reference / 'release/dumps.npz')
    port = load(candidate / 'dumps.npz')
    independent = load(athena) if athena else None
    if independent:
        independent['u'] = independent['p'] / ((shock.gamma - 1) * independent['rho'])

    ink, subtle, blue, teal, gold = '#142b40', '#446178', '#243e62', '#007e76', '#ca7114'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.edgecolor': '#bdccd6',
                         'xtick.color': subtle, 'ytick.color': subtle, 'axes.labelcolor': subtle,
                         'axes.spines.top': False, 'axes.spines.right': False})
    limit = .49 if 'wide' in report else .45
    fig, axes = plt.subplots(len(shock.fields)//2, 2, figsize=(12.8, 3 + 1.2*len(shock.fields)), sharex=True)
    fig.subplots_adjust(left=.075, right=.97, bottom=.12, top=.81, hspace=.50, wspace=.18)
    fig.text(.075, .944, f'{title} shock tube', fontsize=24, weight='bold')
    fig.text(.075, .906, f"NDSPMHD v2.1   /   t = {shock.end:g}   /   {report['n']:,} particles   /   "
             f"{report['steps']['warpSPH'][-1]:,} steps   /   Warp CUDA, double precision", fontsize=12, color=subtle)
    legend = [Line2D([], [], color=blue, lw=2, label='NDSPMHD Fortran'),
              Line2D([], [], ls='', marker='o', ms=5, color=teal, markerfacecolor='white', label='warpSPH')]
    if independent:
        legend.append(Line2D([], [], color=gold, ls='--', lw=1.5,
                             label=f"Athena++   ·   {len(independent['x']):,} cells"))
    fig.legend(handles=legend, loc='center left', bbox_to_anchor=(.066, .863), ncol=3, frameon=False, fontsize=11)
    fields = ('Density  ρ', 'Gas pressure  P', 'Normal velocity  vₓ', 'Transverse velocity  vᵧ',
              'Transverse field  Bᵧ', 'Thermal energy per mass  u')
    if 'vz' in shock.fields:
        fields += ('Out-of-plane velocity  v_z', 'Out-of-plane field  B_z')
    for ax, key, label in zip(axes.flat, shock.fields, fields, strict=True):
        test = report.get('wide', report['profiles'][-1]['spatial'])[key]
        ax.set_title(label, loc='left', fontsize=12, fontweight='bold', pad=9)
        ax.set_title(f"Peak / range   {test['peakFraction']:.2e}", loc='right', fontsize=9.5, color=subtle, pad=9)
        ax.set_xlim(-limit, limit)
        ax.set_xticks([-.4, -.2, 0., .2, .4])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='y', color='#e6ecf1')
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
        if independent:
            ax.plot(independent['x'], independent[key], color=gold, lw=1.65, ls='--')
        ax.plot(original['x'][-1], original[key][-1], lw=2, color=blue)
        # Thin only the displayed markers, sampling in x so both plateaus are legible.
        positions = port['x'][-1]
        indices = np.unique(np.searchsorted(positions, np.linspace(-limit, limit, 180)))
        ax.plot(positions[indices], port[key][-1, indices], 'o', ms=3, markerfacecolor='white',
                markeredgewidth=.9, markeredgecolor=teal)
        ax.margins(y=.12)
    for ax in axes[-1]:
        ax.set_xlabel('Position  x')
    fig.text(.075, .038, 'Dimensionless units. Peak errors compare warpSPH with Fortran at 4,096 equally spaced '
             f'locations in [−{limit}, {limit}]. Markers are thinned for display.', fontsize=10, color=subtle)
    fig.savefig(target, dpi=175, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--athena', type=Path)
    args = parser.parse_args()
    plot(args.reference, args.candidate, args.target, args.athena)
