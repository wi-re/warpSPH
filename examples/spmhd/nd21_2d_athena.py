"""Capture an independent periodic Athena++ HLLD Orszag–Tang grid reference."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from nd21_2d_reference import GAMMA, VORTEX
from nd21_athena import COLUMNS, runAthena


_FIELDS = dict(COLUMNS, y='x2v')
_END = 0.5
_INTERVAL = 0.01
_TARGETS = np.array([0., 0.1, 0.15, _END])


def athenaInput(nx):
    """Single periodic FP64 table block using the stock Orszag–Tang generator."""
    sections = {
        'job': dict(problem_id=VORTEX.name),
        'output1': dict(file_type='tab', variable='prim', data_format='%24.16e', dt=_INTERVAL),
        'time': dict(cfl_number=0.4, nlim=-1, tlim=_END, integrator='vl2', xorder=2, ncycle_out=1),
        'mesh': dict(nx1=nx, x1min=-0.5, x1max=0.5, ix1_bc='periodic', ox1_bc='periodic',
                     nx2=nx, x2min=-0.5, x2max=0.5, ix2_bc='periodic', ox2_bc='periodic',
                     nx3=1, x3min=-0.5, x3max=0.5, ix3_bc='periodic', ox3_bc='periodic', num_threads=1),
        'meshblock': dict(nx1=nx, nx2=nx, nx3=1),
        'hydro': dict(gamma=GAMMA),
    }
    return '\n\n'.join(
        f'<{section}>\n' + '\n'.join(f'{key} = {value}' for key, value in entries.items())
        for section, entries in sections.items()) + '\n'


def readGrid(path, nx):
    with path.open() as source:
        match = re.search(r'time=(\S+)\s+cycle=(\d+)', source.readline())
        columns = source.readline().split()[1:]
        table = np.loadtxt(source)
    if (match is None or table.shape != (nx * nx, len(columns)) or not np.isfinite(table).all()
            or len(set(columns)) != len(columns)):
        raise ValueError(f'Unexpected Athena++ grid table in {path}')
    columns = dict(zip(columns, table.T, strict=True))
    data = {key: columns[label].reshape(nx, nx) for key, label in _FIELDS.items()}
    grid = -0.5 + (np.arange(nx) + 0.5) / nx
    if (not np.array_equal(data['x'], np.broadcast_to(grid[None, :], (nx, nx)))
            or not np.array_equal(data['y'], np.broadcast_to(grid[:, None], (nx, nx)))
            or data['rho'].min() <= 0. or data['p'].min() <= 0.):
        raise ValueError(f'Invalid Cartesian primitive state in {path}')
    data['u'] = data['p'] / ((GAMMA - 1.) * data['rho'])
    # Cell-centred periodic difference for the VisPy diagnostic. Athena's
    # constrained-transport divergence uses the native face fields.
    data['divB'] = (0.5 * nx) * (np.roll(data['Bx'], -1, axis=1) - np.roll(data['Bx'], 1, axis=1)
                                + np.roll(data['By'], -1, axis=0) - np.roll(data['By'], 1, axis=0))
    return int(match[2]), float(match[1]), data


def interpolateTargets(times, targets, snapshots):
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
    data['target_u'] = data['target_p'] / ((GAMMA - 1.) * data['target_rho'])
    return dict(targetTime=targets, targetBracketTime=times[np.column_stack((lower, upper))],
                targetUpperWeight=weight, **data)


def capture(root, nx, clocks):
    from nd21_2d_frames import Frames
    from warpSPH.runner.media import encodeFrames

    view = Frames(root, VORTEX, f'Athena++ HLLD / CT   {nx}×{nx}')
    steps, times, snapshots = [], [], []
    try:
        for path in sorted(root.glob('*.block0.*.tab')):
            step, headerTime, frame = readGrid(path, nx)
            if not ((step == 0 if not steps else steps[-1] < step) and step < len(clocks)):
                raise ValueError(f'Unexpected Athena++ output cycle {step}')
            t = clocks[step]
            if headerTime != float(f'{t:e}'):
                raise ValueError(f'Snapshot and solver clocks disagree at cycle {step}')
            speed = np.sqrt(sum(frame[k]**2 for k in ('vx', 'vy', 'vz'))).max()
            if not steps:
                alarm = 100 * max(1., speed)
                x, y = frame['x'], frame['y']
            if speed > alarm:
                raise RuntimeError(f'VELOCITY ALARM at cycle {step}')
            steps.append(step)
            times.append(t)
            snapshots.append({k: v for k, v in frame.items() if k not in ('x', 'y')})
            row = {k: v.ravel() for k, v in frame.items()}
            view.draw(dict(row, time=t, h=1. / nx), step)
    finally:
        view.close()
    if not steps or steps[-1] != len(clocks) - 1:
        raise RuntimeError('Athena++ endpoint table is missing')
    times = np.asarray(times)
    fields = {k: np.stack([frame[k] for frame in snapshots]) for k in snapshots[0]}
    targets = interpolateTargets(times, _TARGETS, fields)
    np.savez(root / 'reference.npz', x=x, y=y, time=times, step=steps, nx=nx, gamma=GAMMA, mu=1.,
             **fields, **targets)
    if not encodeFrames(str(root), framerate=10, gif=False):
        raise RuntimeError('Unable to encode Athena++ reference movie')
    return len(steps), targets['targetBracketTime'].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nx', type=int, choices=(128, 256), default=128)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--executable', type=Path, required=True)
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    configuration = subprocess.check_output([str(executable), '-c'], text=True, timeout=10.)
    settings = (r'Problem generator:\s+orszag_tang', r'Coordinate system:\s+cartesian',
                r'Equation of state:\s+adiabatic', r'Riemann solver:\s+hlld',
                r'Magnetic fields:\s+ON', r'Floating-point precision:\s+double')
    if not all(re.search(setting, configuration) for setting in settings):
        raise ValueError('Need a double-precision Cartesian Athena++ orszag_tang build with adiabatic HLLD MHD')
    root = args.exportRoot.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'configure.log').write_text(configuration)
    (root / 'athinput').write_text(athenaInput(args.nx))
    tree = executable.parent.parent
    for item in ('build-command.txt', 'build.log', 'src/pgen/orszag_tang.cpp', 'inputs/mhd/athinput.orszag-tang'):
        source = tree / item
        if source.is_file():
            shutil.copy2(source, root / source.name)
    with executable.open('rb') as binary:
        digest = hashlib.file_digest(binary, 'sha256').hexdigest()
    command = [str(executable), '-i', 'athinput']
    clocks, wall = runAthena(root, command, _END)
    steps = len(clocks) - 1
    timing = dict(nx=args.nx, time=clocks[-1], steps=steps, seconds=wall,
                  msPerStep=1000 * wall / steps, command=command, executableSHA256=digest)
    (root / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
    print(json.dumps(timing), flush=True)
    count, brackets = capture(root, args.nx, clocks)
    print(f'Wrote {count} Athena++ frames and reference.npz, target time brackets {brackets}', flush=True)


if __name__ == '__main__':
    main()
