"""Static plates for the periodic release comparison. Videos use VisPy."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from validate_nd21 import load


INK, MUTED, BLUE, GREEN, COPPER = '#112941', '#476175', '#234578', '#008077', '#bf501f'


def style():
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#b3c6d1', 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlepad': 11})


def report(root, case, run='warp'):
    return json.loads((root/case/run/'comparison.json').read_text())


def profile(root, case, t, run='warp'):
    with np.load(root/case/run/'dumps.npz') as file:
        i, = np.flatnonzero(file['time'] == t)
        return {k: file[k][i] for k in ('x', 'y', 'rho', 'Bx', 'By', 'Bz')}


def wave(root):
    fig = plt.figure(figsize=(12, 8.1))
    axes = fig.subplots(2, 2, gridspec_kw=dict(height_ratios=[1., .8]))
    fig.subplots_adjust(left=.09, right=.96, top=.78, bottom=.135, wspace=.25, hspace=.51)
    fig.text(.065, .923, 'Oblique Alfvén wave', size=23, weight='bold')
    fig.text(.065, .873, 'Circular polarization   /   30° propagation angle   /   32 × 64 particles   /   quintic kernel',
             size=12, color=MUTED)
    phase = np.linspace(0., 1., 800)
    for t, ax in zip((1., 5.), axes[0]):
        ax.plot(phase, .1*np.sin(2*np.pi*phase), color=COPPER, ls='--', lw=1.9, label='Exact wave')
        for name, color, label in [('ref/release', BLUE, 'NDSPMHD v2.1'), ('warp', GREEN, 'Warp CUDA')]:
            s = profile(root, 'mstable', t, name)
            x = (np.sqrt(.75)*s['x']+.5*s['y']) % 1.
            b = np.sqrt(.75)*s['By']-.5*s['Bx']
            order = np.argsort(x)
            if name == 'warp':
                q = order[::15]
                ax.plot(x[q], b[q], 'o', ms=3.8, markerfacecolor='white', markeredgecolor=color, label=label)
            else:
                ax.plot(x[order], b[order], color=color, lw=2.3, label=label)
        ax.set(xlim=(0., 1.), ylim=(-.117, .117), xlabel='Distance along the field  /  wavelength',
               ylabel='Transverse field')
        ax.set_title('After one period' if t == 1 else 'After five periods', loc='left')
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(.97, .971), ncol=3, frameon=False)
    for case, title, color in [('wave16', '16 × 32', COPPER), ('mstable', '32 × 64', BLUE),
                               ('wave64-period', '64 × 128', GREEN)]:
        r = report(root, case)['warpSPH']['profiles']
        t = [p['time'] for p in r]
        for ax, key in zip(axes[1], ('relativeRMS', 'amplitude')):
            values = [p['field'][key] for p in r]
            ax.plot(t, np.array(values)*100, color=color, lw=2., label=title)
            ax.scatter(t[-1], values[-1]*100, c=color, s=23, zorder=3)
            ax.set_xlabel('Wave periods')
    axes[1, 0].set_title('Transverse field error', loc='left')
    axes[1, 0].set_ylabel('Relative RMS  (%)')
    axes[1, 1].set_title('Amplitude of the fundamental', loc='left')
    axes[1, 1].set_ylabel('Initial amplitude  (%)')
    axes[1, 0].legend(loc='upper left', frameon=False)
    for ax in axes.flat:
        ax.grid(axis='y', color='#e4ebef')
        ax.set_axisbelow(True)
    fig.text(.065, .039, 'Errors include both transverse components. The finest run covers one period. '
             'The upper panels show every 15th Warp CUDA particle.', color=MUTED)
    fig.savefig(root/'wave.png', dpi=165, facecolor='white')
    plt.close(fig)


def raster(particles, values, resolution=300):
    """Periodic linear interpolation for display only. Scores use unrendered states."""
    from scipy.interpolate import LinearNDInterpolator
    points = np.column_stack((particles['x'], particles['y']))
    source, signal = [], []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shifted = points + (i, j)
            visible = np.max(np.abs(shifted), axis=1) < .62
            source.append(shifted[visible])
            signal.append(values[visible])
    centres = (np.arange(resolution)+.5)/resolution-.5
    result = LinearNDInterpolator(np.vstack(source), np.concatenate(signal))(*np.meshgrid(centres, centres))
    if not np.isfinite(result).all():
        raise ValueError('Incomplete periodic raster')
    return result


def vortex(root, full):
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 9.5))
    fig.subplots_adjust(left=.055, right=.891, top=.808, bottom=.127, hspace=.16, wspace=.06)
    n = 128 if full else 64
    case = 'morstang' if full else 'ot64'
    fig.text(.056, .921, 'Orszag–Tang vortex', fontsize=24, weight='bold')
    fig.text(.056, .872, f'Interacting shocks at t = 0.5   /   {n} × {n} particles   /   periodic unit square',
             fontsize=12, color=MUTED)
    data = [profile(root, case, .5, name) for name in ('ref/release', 'warp')]
    grid = load(root/'athena/reference.npz')
    idx, = np.flatnonzero(grid['time'] == .5)
    data.append({k: grid[k][idx] for k in ('rho', 'Bx', 'By')})
    for col, (title, values) in enumerate(zip(('NDSPMHD v2.1', 'Warp CUDA', 'Athena++   /   128 × 128 cells'), data)):
        axes[0, col].set_title(title, fontsize=13)
        for row, (value, top, cmap) in enumerate(((values['rho'], .55, 'magma'),
                                                (.5*(values['Bx']**2+values['By']**2), .17, 'viridis'))):
            ax = axes[row, col]
            image = ax.imshow(raster(values, value) if col < 2 else value, origin='lower',
                              vmin=0., vmax=top, cmap=cmap, extent=(-.5,.5,-.5,.5))
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(('Density', 'Magnetic pressure')[row], labelpad=11, weight='bold', fontsize=12)
            if col == 2:
                cax = fig.add_axes([.911, .514 if row == 0 else .151, .012, .268])
                fig.colorbar(image, cax=cax)
    fig.text(.056, .058, 'Identical color limits within each row. Particle fields are linearly interpolated for display. '
             'The grid solution uses HLLD and constrained transport.', color=MUTED)
    fig.savefig(root/('vortex128.png' if full else 'vortex64.png'), dpi=160, facecolor='white')
    plt.close(fig)


def cleaning(root):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    fig.subplots_adjust(left=.095, right=.965, top=.787, bottom=.143, wspace=.26, hspace=.50)
    fig.text(.068, .925, 'What divergence cleaning changes', fontsize=23, weight='bold')
    fig.text(.068, .88, 'Orszag–Tang   /   64 × 64 particles   /   same initial conditions and dissipation', fontsize=12, color=MUTED)
    for folder, label, color in [('warp', 'Release settings', BLUE), ('constrained', 'Constrained cleaning   σ = 0.3', GREEN)]:
        data = profile(root, 'ot64', .5, folder)
        with np.load(root/'ot64'/folder/'dumps.npz') as series:
            measure = series['h'][-1]*abs(series['divB'][-1])/np.maximum(
                np.sqrt(data['Bx']**2+data['By']**2+data['Bz']**2), 1.e-14)
        ax = axes[0, int(folder == 'constrained')]
        im = ax.imshow(raster(data, np.log10(measure.clip(1.e-6))), cmap='inferno', vmin=-4, vmax=0,
                       extent=(-.5,.5,-.5,.5), origin='lower')
        ax.set_title(label, loc='left', color=color)
        ax.set(xticks=[], yticks=[])
        r = report(root, 'ot64', folder)['warpSPH']['profiles']
        for k, axis in zip(('mean', 'energyChange'), axes[1]):
            axis.plot([p['time'] for p in r], [100*p[k] for p in r], color=color, lw=2.3, label=label)
            axis.set_xlabel('Time')
            axis.grid(axis='y', color='#e3ebf0')
    fig.colorbar(im, cax=fig.add_axes([.901, .54, .012, .239]), ticks=[-4,-3,-2,-1,0]).set_label('log₁₀ error')
    axes[1, 0].set_title('Mean normalized divergence', loc='left')
    axes[1, 0].set_ylabel('Mean  h |div B| / |B|  (%)')
    axes[1, 1].set_title('Gas, kinetic and magnetic energy', loc='left')
    axes[1, 1].set_ylabel('Change from initial energy  (%)')
    axes[1, 0].legend(frameon=False, loc='upper left', fontsize=9)
    fig.text(.068, .045, 'Maps show the release divergence estimate at t = 0.5. Energy excludes the cleaning field and damping losses. '
             'Both runs use the same Courant factor.', color=MUTED)
    fig.savefig(root/'cleaning.png', dpi=165, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    style()
    wave(args.root)
    vortex(args.root, False)
    cleaning(args.root)
    if (args.root/'morstang/warp/dumps.npz').exists():
        vortex(args.root, True)
