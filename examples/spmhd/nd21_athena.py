"""Capture a 4096-cell Athena++ HLLD reference for the NDSPMHD inflow shocks."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import queue
import re
import shutil
import subprocess
from threading import Thread
import time

import numpy as np

from nd21_reference import SHOCKS


RELEASE_ROOT = Path(__file__).resolve().parents[2] / 'reports/spmhd/nd21/ref/release'
CELLS = 4096
COLUMNS = dict(x='x1v', rho='rho', p='press', vx='vel1', vy='vel2', vz='vel3',
               Bx='Bcc1', By='Bcc2', Bz='Bcc3')
CYCLE = re.compile(r'^cycle=(\d+)\s+time=(\S+)\s+dt=(\S+)')


def athenaInput(shock, deck):
    """Use the actual eight rows of the released .shk deck, preserving its tokens."""
    rows = [row.split() for row in deck.splitlines() if row.strip()]
    if [len(row) for row in rows] != [2, 2, 2, 2, 2, 1, 2, 2]:
        raise ValueError(f'Unexpected shock deck for {shock.name}')
    if not all(math.isfinite(float(token)) for row in rows for token in row):
        raise ValueError(f'Non-finite state in {shock.name}.shk')
    if float(rows[5][0]) != shock.bx:
        raise ValueError(f'Normal field differs from {shock.name} metadata')
    states = dict(shock_dir=1, xshock=0.)
    for name, row in zip(('d', 'p', 'u', 'v', 'w', 'bx', 'by', 'bz'), rows, strict=True):
        states[name + 'l'], states[name + 'r'] = row[0], row[-1]
    sections = {
        'job': dict(problem_id=shock.name),
        'output1': dict(file_type='tab', variable='prim', data_format='%24.16e', dt=shock.interval),
        'time': dict(cfl_number=0.4, nlim=-1, tlim=shock.end, integrator='vl2', xorder=2, ncycle_out=1),
        'mesh': dict(nx1=CELLS, x1min=-0.5, x1max=0.5, ix1_bc='outflow', ox1_bc='outflow',
                     nx2=1, x2min=-0.5, x2max=0.5, ix2_bc='periodic', ox2_bc='periodic',
                     nx3=1, x3min=-0.5, x3max=0.5, ix3_bc='periodic', ox3_bc='periodic', num_threads=1),
        'meshblock': dict(nx1=CELLS),
        'hydro': dict(gamma=shock.gamma),
        'problem': states,
    }
    return '\n\n'.join(
        f'<{section}>\n' + '\n'.join(f'{key} = {value}' for key, value in entries.items())
        for section, entries in sections.items()) + '\n'


def _relay(stream, lines):
    try:
        for line in stream:
            lines.put(line)
    finally:
        lines.put(None)


def runAthena(root, command, end, *, idleSeconds=30.):
    """Track every double-precision cycle clock and stop if progress stalls."""
    start = time.perf_counter()
    lastPrint = start - 1.
    lastAdvance = start
    clocks = []
    dtInitial = None
    with (root / 'solver.log').open('w', buffering=1) as log, subprocess.Popen(
        command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    ) as process:
        lines = queue.Queue()
        reader = Thread(target=_relay, args=(process.stdout, lines), daemon=True)
        reader.start()
        try:
            while True:
                try:
                    line = lines.get(timeout=idleSeconds)
                except queue.Empty as error:
                    raise RuntimeError('stopping: Athena++ stopped reporting progress') from error
                if line is None:
                    break
                log.write(line)
                match = CYCLE.match(line)
                if not match:
                    if 'FATAL ERROR' in line or time.perf_counter() - lastAdvance > idleSeconds:
                        raise RuntimeError(f'stopping: check {root / "solver.log"}')
                    continue
                step = int(match[1])
                t, dt = float(match[2]), float(match[3])
                if dtInitial is None:
                    dtInitial = dt
                if (not math.isfinite(t) or not math.isfinite(dt) or step != len(clocks)
                        or (clocks and t <= clocks[-1])
                        or (t < end and (dt <= 0. or (dt < 1e-3 * dtInitial and dt < end - t)))):
                    raise RuntimeError(f'stopping on stalled or non-finite Athena++ cycle {step}, t={t}, dt={dt}')
                clocks.append(t)
                lastAdvance = time.perf_counter()
                if lastAdvance - lastPrint >= 0.1 or t >= end:
                    print(line.strip(), flush=True)
                    lastPrint = lastAdvance
            if process.wait(timeout=idleSeconds) or len(clocks) < 2 or clocks[-1] != end:
                raise RuntimeError(f'Athena++ did not finish at t={end}. Check {root / "solver.log"}')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            reader.join(timeout=5.)
    return clocks, time.perf_counter() - start


def readTable(path):
    """Read a single full-domain primitive table with the original cycle index."""
    with path.open() as source:
        match = re.search(r'time=(\S+)\s+cycle=(\d+)', source.readline())
        columns = source.readline().split()[1:]
        if match is None:
            raise ValueError(f'Missing Athena++ clock in {path}')
        table = np.loadtxt(source)
    if table.shape != (CELLS, len(columns)) or not np.isfinite(table).all() or len(set(columns)) != len(columns):
        raise ValueError(f'Unexpected table shape or non-finite Athena++ state in {path}')
    fields = dict(zip(columns, table.T, strict=True))
    return int(match[2]), float(match[1]), {name: fields[column] for name, column in COLUMNS.items()}


def capture(root, shock, clocks):
    from brio_wu_plot import BrioWuProfiles
    from warpSPH.runner.media import encodeFrames

    viewer = BrioWuProfiles(root, {}, paper=True, tube=shock.name)
    viewer.caseTitle = f'Athena++ HLLD   /   {shock.title}   /   {CELLS:,} cells'
    centres = -0.5 + (np.arange(CELLS) + 0.5) / CELLS
    tables = sorted(root.glob('*.block0.*.tab'))
    previous = -1
    try:
        for path in tables:
            step, headerTime, data = readTable(path)
            if not previous < step < len(clocks) or (previous == -1 and step != 0):
                raise ValueError(f'Unexpected Athena++ output cycle {step}')
            current = clocks[step]
            # The table header uses %e. The cycle log contains the full clock.
            if headerTime != float(f'{current:e}'):
                raise ValueError(f'Table and solver clocks disagree at cycle {step}')
            if (not np.array_equal(data['x'], centres) or min(data['rho']) <= 0. or min(data['p']) <= 0.
                    or np.max(np.abs(data['Bx'] - shock.bx)) > 1e-12):
                raise ValueError(f'Invalid grid, pressure, density or normal field in cycle {step}')
            speed = np.sqrt(sum(data[key]**2 for key in ('vx', 'vy', 'vz')))
            if step == 0:
                alarm = 100 * max(1., float(speed.max()))
            if speed.max() > alarm:
                raise RuntimeError(f'VELOCITY ALARM in Athena++ profile at cycle {step}')
            data['u'] = data['p'] / ((shock.gamma - 1.) * data['rho'])
            viewer.draw(data, current, step)
            previous = step
    finally:
        viewer.close()
    if previous != len(clocks) - 1:
        raise RuntimeError('Athena++ endpoint table is missing')
    np.savez(root / 'reference.npz', **data, time=clocks[previous], gamma=shock.gamma, mu=1.,
             n=CELLS, step=previous, case=shock.name)
    if not encodeFrames(str(root), framerate=4, gif=False):
        raise RuntimeError('Unable to encode Athena++ reference movie')
    return len(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('mshk3', 'mshk7'), required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--releaseRoot', type=Path, default=RELEASE_ROOT,
                        help='Directory containing the unpacked ndspmhd-examples archive')
    args = parser.parse_args()
    shock = SHOCKS[args.case]
    release = args.releaseRoot / shock.path
    deck = release / f'{shock.name}.shk'
    original = release / f'{shock.name}.in'
    generated = athenaInput(shock, deck.read_text())
    executable = args.executable.resolve(strict=True)
    configuration = subprocess.check_output([str(executable), '-c'], text=True, timeout=10.)
    required = (r'Problem generator:\s+shock_tube', r'Coordinate system:\s+cartesian',
                r'Equation of state:\s+adiabatic', r'Riemann solver:\s+hlld',
                r'Magnetic fields:\s+ON', r'Floating-point precision:\s+double')
    if not all(re.search(setting, configuration) for setting in required):
        raise ValueError('Need a Cartesian Athena++ shock_tube build with adiabatic HLLD MHD in double precision')

    root = args.exportRoot.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(deck, root / deck.name)
    shutil.copy2(original, root / original.name)
    (root / 'configure.log').write_text(configuration)
    (root / 'athinput').write_text(generated)
    command = [str(executable), '-i', 'athinput']
    with executable.open('rb') as binary:
        digest = hashlib.file_digest(binary, 'sha256').hexdigest()
    clocks, wall = runAthena(root, command, shock.end)
    steps = len(clocks) - 1
    info = dict(case=shock.name, n=CELLS, time=clocks[-1], steps=steps, seconds=wall,
                msPerStep=1000 * wall / steps, command=command, executableSHA256=digest)
    (root / 'timing.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info), flush=True)
    frames = capture(root, shock, clocks)
    print(f'Wrote {frames} Athena++ frames and {root / "reference.npz"}', flush=True)


if __name__ == '__main__':
    main()
