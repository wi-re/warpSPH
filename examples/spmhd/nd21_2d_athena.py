"""Capture independent periodic planar grid references with Athena++ HLLD."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from nd21_2d_reference import CASES, VORTEX
from nd21_athena import COLUMNS, runAthena


_FIELDS = dict(COLUMNS, y='x2v')
_FACE_FIELDS = dict(BxFace='B1', ByFace='B2', BzFace='B3')
_SHEETS = ('sheet64', 'sheet64-long')
_LAYERS = ('kh64', 'kh64-weak', 'kh64-strong')
_DECKS = {'vortex': replace(VORTEX, end=.5, courant=.4), 'blast': CASES['blast64'],
          **{k: CASES[k] for k in (*_LAYERS, *_SHEETS)}}
_GENERATORS = {'vortex': 'orszag_tang', 'blast': 'blast',
               **dict.fromkeys(_LAYERS, 'kh'), **dict.fromkeys(_SHEETS, 'warpsph_sheet')}
_RESOLUTIONS = {'vortex': (128, 256), 'blast': (256, 512),
                **dict.fromkeys((*_LAYERS, *_SHEETS), (128, 256))}
_KH_SHA = 'dd6422a9edf3234a7d157990679bd8ce08a6328a0a81d088b57a8b7a5c0b5cef'
_BLAST_INPUT = dict(radius=.125, ramp=0., pamb=1., prat=100., damb=1., drat=1.,
                    b0=10., angle=0., x1_0=0., x2_0=0., x3_0=0.)


def athenaInput(nx, case='vortex'):
    """Single periodic FP64 table block for a pinned Athena++ generator."""
    deck = _DECKS[case]
    variable = 'prim,b' if deck.blast or deck.layer or deck.sheet else 'prim'
    lo, hi = deck.bounds
    sections = {
        'job': dict(problem_id=deck.name),
        'output1': dict(file_type='tab', variable=variable, data_format='%24.16e', dt=deck.interval),
        'time': dict(cfl_number=deck.courant, nlim=-1, tlim=deck.end, integrator='vl2', xorder=2, ncycle_out=1),
        'mesh': dict(nx1=nx, x1min=lo[0], x1max=hi[0], ix1_bc='periodic', ox1_bc='periodic',
                     nx2=nx, x2min=lo[1], x2max=hi[1], ix2_bc='periodic', ox2_bc='periodic',
                     nx3=1, x3min=-0.5, x3max=0.5, ix3_bc='periodic', ox3_bc='periodic', num_threads=1),
        'meshblock': dict(nx1=nx, nx2=nx, nx3=1),
        'hydro': dict(gamma=deck.gamma),
    }
    if deck.blast:
        sections['problem'] = _BLAST_INPUT
    if deck.layer:
        sections['problem'] = dict(iprob=1, vflow=.5, drat=2., amp=.025, b0=deck.layerBx)
    return '\n\n'.join(
        f'<{section}>\n' + '\n'.join(f'{key} = {value}' for key, value in entries.items())
        for section, entries in sections.items()) + '\n'


def readGrid(path, nx, *, gamma=VORTEX.gamma, faceFields=False, extent=(-.5, .5)):
    with path.open() as source:
        match = re.search(r'time=(\S+)\s+cycle=(\d+)', source.readline())
        columns = source.readline().split()[1:]
        table = np.loadtxt(source)
    if (match is None or table.shape != (nx * nx, len(columns)) or not np.isfinite(table).all()
            or len(set(columns)) != len(columns)):
        raise ValueError(f'Unexpected Athena++ grid table in {path}')
    columns = dict(zip(columns, table.T, strict=True))
    fields = _FIELDS | _FACE_FIELDS if faceFields else _FIELDS
    if not set(fields.values()).issubset(columns):
        raise ValueError(f'Missing Athena++ grid fields in {path}')
    data = {key: columns[label].reshape(nx, nx) for key, label in fields.items()}
    dx = (extent[1] - extent[0]) / nx
    grid = extent[0] + (np.arange(nx) + 0.5) * dx
    if (not np.array_equal(data['x'], np.broadcast_to(grid[None, :], (nx, nx)))
            or not np.array_equal(data['y'], np.broadcast_to(grid[:, None], (nx, nx)))
            or data['rho'].min() <= 0. or data['p'].min() <= 0.):
        raise ValueError(f'Invalid Cartesian primitive state in {path}')
    data['u'] = data['p'] / ((gamma - 1.) * data['rho'])
    if faceFields:
        # The table stores the lower face of each cell. The next cell supplies
        # the upper face, including through the single block's periodic seam.
        bx, by = data['BxFace'], data['ByFace']
        data['divB'] = (1. / dx) * ((np.roll(bx, -1, axis=1)-bx) + (np.roll(by, -1, axis=0)-by))
    else:
        # Preserve the cell-centred visual diagnostic for the vortex dataset.
        data['divB'] = (0.5 / dx) * (np.roll(data['Bx'], -1, axis=1) - np.roll(data['Bx'], 1, axis=1)
                                    + np.roll(data['By'], -1, axis=0) - np.roll(data['By'], 1, axis=0))
    return int(match[2]), float(match[1]), data


def checkSheetInitial(row):
    x, y = row['x'], row['y']
    by = np.where((x >= .5) & (x <= 1.5), -1., 1.)
    if (np.any(row['rho'] != 1.) or not np.allclose(row['p'], .1, rtol=0., atol=2.e-15)
            or not np.allclose(row['vx'], .1*np.sin(np.pi*y), rtol=0., atol=2.e-15)
            or any(np.any(row[k] != 0.) for k in ('vy', 'vz', 'Bx', 'Bz', 'BxFace', 'BzFace'))
            or any(not np.array_equal(row[k], by) for k in ('By', 'ByFace'))):
        raise ValueError('Athena++ initial state differs from the prescribed current sheet')


def checkBlastInitial(row):
    """Verify the first dump has the prescribed TP2012 cell-centered initial state."""
    radius = np.hypot(row['x'], row['y'])
    pressure = _BLAST_INPUT['pamb'] * np.where(radius < _BLAST_INPUT['radius'], _BLAST_INPUT['prat'], 1.)
    if (not np.allclose(row['p'], pressure, atol=1.e-12, rtol=0.)
            or not np.all(row['rho'] == _BLAST_INPUT['damb'])
            or any(np.any(row[key] != _BLAST_INPUT['b0']) for key in ('Bx', 'BxFace'))
            or any(np.any(row[key] != 0.) for key in ('vx', 'vy', 'vz', 'By', 'Bz', 'ByFace', 'BzFace'))):
        raise ValueError('Athena++ blast initial snapshot differs from the prescribed state')


def checkLayerInitial(row, deck):
    """Reject a stock random-seed run or a mismatched parallel field."""
    x, y = row['x'], row['y']
    inner = np.abs(y) < .25
    signed = np.where(y < 0., .025, -.025)
    vy = np.where(np.abs(np.abs(y)-.25) < .025, signed*np.sin(2.*3.1415926536*(x+.5)*6.), 0.)
    if (not np.array_equal(row['rho'], np.where(inner, 2., 1.))
            or not np.array_equal(row['vx'], np.where(inner, -.5, .5))
            or not np.allclose(row['vy'], vy, atol=1.e-14, rtol=0.)
            or not np.allclose(row['p'], 2.5, atol=1.e-14, rtol=0.)
            or any(np.any(row[k] != deck.layerBx) for k in ('Bx', 'BxFace'))
            or any(np.any(row[k]) for k in ('By', 'Bz', 'ByFace', 'BzFace', 'vz'))):
        raise ValueError('Athena++ shear setup differs from the prescribed layer')


def interpolateTargets(times, targets, snapshots, *, gamma=VORTEX.gamma):
    """Linearly interpolate primitive snapshots using the exact logged times."""
    if (times.ndim != 1 or not np.all(np.diff(times) > 0.)
            or targets.min() < times[0] or targets.max() > times[-1]):
        raise ValueError('Athena++ snapshots must bracket all requested comparison times')
    upper = np.searchsorted(times, targets)
    lower = np.where(times[upper] == targets, upper, upper - 1)
    duration = times[upper] - times[lower]
    weight = np.divide(targets - times[lower], duration, out=np.zeros_like(targets), where=duration > 0.)
    data = {f'target_{key}': frames[lower] + weight[:, None, None] * (frames[upper] - frames[lower])
            for key, frames in snapshots.items()}
    data['target_u'] = data['target_p'] / ((gamma - 1.) * data['target_rho'])
    return dict(targetTime=targets, targetBracketTime=times[np.column_stack((lower, upper))],
                targetUpperWeight=weight, **data)


def capture(root, nx, clocks, case='vortex'):
    from nd21_2d_frames import Frames
    from warpSPH.runner.media import encodeFrames

    deck = _DECKS[case]
    useFaces = deck.blast or deck.layer or deck.sheet
    extent = deck.bounds[:, 0]
    title = f'Athena++ CT {nx}²' if useFaces else f'Athena++ HLLD / CT   {nx}×{nx}'
    view = Frames(root, deck, title)
    steps, times, snapshots = [], [], []
    try:
        for path in sorted(root.glob('*.block0.*.tab')):
            step, headerTime, frame = readGrid(path, nx, gamma=deck.gamma, faceFields=useFaces,
                                                 extent=extent)
            if not ((step == 0 if not steps else steps[-1] < step) and step < len(clocks)):
                raise ValueError(f'Unexpected Athena++ output cycle {step}')
            t = clocks[step]
            if headerTime != float(f'{t:e}'):
                raise ValueError(f'Snapshot and solver clocks disagree at cycle {step}')
            speed = np.sqrt(sum(frame[k]**2 for k in ('vx', 'vy', 'vz'))).max()
            if not steps:
                expectedSpeed = 1.
                if deck.blast:
                    checkBlastInitial(frame)
                    expectedSpeed = np.sqrt((deck.gamma*_BLAST_INPUT['pamb'] + _BLAST_INPUT['b0']**2)
                                            / _BLAST_INPUT['damb'])
                if deck.sheet:
                    checkSheetInitial(frame)
                if deck.layer:
                    checkLayerInitial(frame, deck)
                alarm = 100 * max(expectedSpeed, speed)
                x, y = frame['x'], frame['y']
            if speed > alarm:
                raise RuntimeError(f'VELOCITY ALARM at cycle {step}')
            steps.append(step)
            times.append(t)
            snapshots.append({k: v for k, v in frame.items() if k not in ('x', 'y')})
            row = {k: v.ravel() for k, v in frame.items()}
            view.draw(dict(row, time=t, h=(extent[1]-extent[0]) / nx), step)
    finally:
        view.close()
    if not steps or steps[-1] != len(clocks) - 1:
        raise RuntimeError('Athena++ endpoint table is missing')
    times = np.asarray(times)
    fields = {k: np.stack([frame[k] for frame in snapshots]) for k in snapshots[0]}
    targetTimes = deck.times if useFaces else np.array([0., .1, .15, deck.end])
    targets = interpolateTargets(times, targetTimes, fields, gamma=deck.gamma)
    divergenceOperator = 'faceCenteredCT' if useFaces else 'centeredDifference'
    np.savez(root / 'reference.npz', x=x, y=y, time=times, step=steps, nx=nx, gamma=deck.gamma, mu=1.,
             case=deck.name, divergenceOperator=divergenceOperator, **fields, **targets)
    if not encodeFrames(str(root), framerate=10, gif=False):
        raise RuntimeError('Unable to encode Athena++ reference movie')
    return len(steps), targets['targetBracketTime'].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=_DECKS, default='vortex')
    parser.add_argument('--nx', type=int, help='128 or 256 for vortex, shear and sheet, 256 or 512 for blast')
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--executable', type=Path, required=True)
    args = parser.parse_args()
    resolutions = _RESOLUTIONS[args.case]
    nx = resolutions[0] if args.nx is None else args.nx
    if nx not in resolutions:
        parser.error(f'--nx for {args.case} must be one of {resolutions}')
    deck, generator = _DECKS[args.case], _GENERATORS[args.case]
    executable = args.executable.resolve(strict=True)
    configuration = subprocess.check_output([str(executable), '-c'], text=True, timeout=10.)
    settings = (rf'Problem generator:\s+{generator}\b', r'Coordinate system:\s+cartesian',
                r'Equation of state:\s+adiabatic', r'Riemann solver:\s+hlld',
                r'Magnetic fields:\s+ON', r'Floating-point precision:\s+double')
    if not all(re.search(setting, configuration) for setting in settings):
        raise ValueError(f'Need a double-precision Cartesian Athena++ {generator} build with adiabatic HLLD MHD')
    root = args.exportRoot.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'configure.log').write_text(configuration)
    (root / 'athinput').write_text(athenaInput(nx, args.case))
    tree = executable.parent.parent
    if deck.sheet and (tree/'src/pgen/warpsph_sheet.cpp').read_bytes() != Path(__file__).with_name(
            'athena_sheet.cpp').read_bytes():
        raise ValueError('Build Athena++ at 5756e631 with examples/spmhd/athena_sheet.cpp')
    if deck.layer and hashlib.sha256((tree/'src/pgen/kh.cpp').read_bytes()).hexdigest() != _KH_SHA:
        raise ValueError('Build Athena++ at 5756e631 with examples/spmhd/athena_kh.patch')
    sourceInput = 'orszag-tang' if args.case == 'vortex' else generator
    for item in ('build-command.txt', 'build.log', f'src/pgen/{generator}.cpp', f'inputs/mhd/athinput.{sourceInput}'):
        source = tree / item
        if source.is_file():
            shutil.copy2(source, root / source.name)
    with executable.open('rb') as binary:
        digest = hashlib.file_digest(binary, 'sha256').hexdigest()
    command = [str(executable), '-i', 'athinput']
    clocks, wall = runAthena(root, command, deck.end)
    steps = len(clocks) - 1
    timing = dict(nx=nx, case=deck.name, time=clocks[-1], steps=steps, seconds=wall,
                  msPerStep=1000 * wall / steps, command=command, executableSHA256=digest)
    (root / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
    print(json.dumps(timing), flush=True)
    count, brackets = capture(root, nx, clocks, args.case)
    print(f'Wrote {count} Athena++ frames and reference.npz, target time brackets {brackets}', flush=True)


if __name__ == '__main__':
    main()
