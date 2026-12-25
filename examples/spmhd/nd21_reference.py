"""Build and capture the two pinned NDSPMHD v2.1 Brio–Wu executables.

Only the diagnostic build writes the internal state at each accepted step.
The public dumps of the pristine executable are the benchmark authority.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tarfile
import time

import numpy as np


ARCHIVES = {
    'ndspmhd-v2.1.tar.gz': '8b10e1c6ade036391f6995e4d1d4f1a06471f32c833111271984db307defba28',
    'ndspmhd-examples-v2.1.tar.gz': '83448e29217fddbd7cf9e0f69e28c099f004ffffdf70a98f1e4b1e7316436a30',
}
# The two columns are the requested left spacing and Courant factor.
CASES = {'mshk1': (.000705, .3), 'half-courant': (.000705, .15),
         'coarse': (.00141, .3), 'fine': (.0003525, .3)}
CASE = Path('ndspmhd-examples/MHD/test1-1.5Dbriowu-shock')
COLUMNS = 'x vx vy vz h rho u m alpha alphaU alphaB Bx By Bz psi p divV divB curlX curlY curlZ gradh dvx dvy dvz'.split()
STATE = 'x m rho h vx vy Bx By u alpha gradh'.split()
TRACE = STATE + 'dvx dvy dbx dby den dalpha drho dh'.split()


def record(stream):
    size, = struct.unpack('<I', stream.read(4))
    payload = stream.read(size)
    if len(payload) != size or stream.read(4) != struct.pack('<I', size):
        raise ValueError('Incomplete gfortran record')
    return payload


def readDump(path):
    """Read only the FP64 1D Cartesian MHD format in v2.1 readwrite_dumps.f90."""
    with path.open('rb') as f:
        header = record(f)
        t, n, total, gamma, hfact, ndim, nv, nc, layout, boundary = struct.unpack_from('<diiddiiiii', header)
        if (gamma, hfact, ndim, nv, nc, layout, boundary) != (2., 1.2, 1, 3, 25, 2, 2) or not 0 < n < total:
            raise ValueError(f'Unexpected mshk1 header in {path}')
        fields = {name: np.frombuffer(record(f), '<f8') for name in COLUMNS}
        fields['kind'] = np.frombuffer(record(f), '<i4')
        if f.read(1) or any(len(col) != total for col in fields.values()):
            raise ValueError('Unexpected particle count or trailing data')
    return dict(fields, time=t, n=n)


def instrument(path):
    # No assignment to a solver variable. Include only physical rows in
    # the trace. Ghost particles remain available in the original dumps.
    source = path.read_text()
    hooks = (' call cpu_time(t_start)', ' call cpu_time(t_end)', ' enddo timestepping')
    if any(source.count(marker) != 1 for marker in hooks):
        raise ValueError('Unexpected release source')
    source = '! Modified by warpSPH on 2026-12-25 to record read-only benchmark diagnostics.\n' + source
    source = source.replace(' call cpu_time(t_start)', """ open(73,file='accepted.bin',access='stream',form='unformatted',status='replace')
 call capture_nd21
 call cpu_time(t_start)""")
    source = source.replace(' call cpu_time(t_end)', ' close(73)\n call cpu_time(t_end)')
    source = source.replace(' enddo timestepping', '    call capture_nd21\n enddo timestepping')
    source += """
subroutine capture_nd21
 use part
 use rates
 use hterms, only:gradh
 use timestep
 implicit none
 integer :: n
 n = npart
 write(73) time, dt, dtcourant, dtforce, dtav, x(1,:n), pmass(:n), rho(:n), hh(:n), &
     vel(1,:n), vel(2,:n), Bevol(1,:n), Bevol(2,:n), en(:n), alpha(1,:n), gradh(:n), &
     force(1,:n), force(2,:n), dBevoldt(1,:n), dBevoldt(2,:n), dendt(:n), daldt(1,:n), drhodt(:n), dhdt(:n)
end subroutine capture_nd21
"""
    path.write_text(source)


def inputs(text, case):
    """Change exactly one line for an explicitly labelled sensitivity control."""
    if case == 'mshk1':
        return text
    key = 'C_cour' if case == 'half-courant' else 'psep'
    psep, courant = CASES[case]
    value = courant if key == 'C_cour' else psep
    changed, count = re.subn(rf'(?m)^( *{key} *= *)[^ ]+', rf'\g<1>{value}', text)
    if count != 1:
        raise ValueError(f'Missing or duplicate {key} in mshk1.in')
    return changed


def build(root, archives, diagnostic, case):
    root.mkdir(parents=True, exist_ok=False)
    for name, digest in ARCHIVES.items():
        path = archives / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Wrong release archive {name}')
        with tarfile.open(path) as tar:
            tar.extractall(root, filter='data')
    if diagnostic:
        instrument(root / 'ndspmhd/src/evolve.f90')
    env = dict(os.environ, NDSPMHD_DIR=str((root / 'ndspmhd').resolve()), SYSTEM='gfortran')
    with (root / 'build.log').open('w') as f:
        subprocess.run(['make', '1D'], check=True, cwd=root / CASE, env=env, stdout=f, stderr=subprocess.STDOUT)
    for name in ('1DSPMHD', 'mshk1.in', 'mshk1.shk'):
        shutil.copy2(root / CASE / name, root / name)
    if case != 'mshk1':
        path = root / 'mshk1.in'
        path.write_text(inputs(path.read_text(), case))


def run(root):
    clock = time.perf_counter()
    env = dict(os.environ, GFORTRAN_UNBUFFERED_ALL='1')
    with (root / 'solver.log').open('w') as log, subprocess.Popen(
        ['./1DSPMHD', 'mshk1.in'], cwd=root, env=env, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        steps = []
        lastTime = -1.
        for line in process.stdout:
            log.write(line)
            log.flush()
            match = re.search(r'\| step =\s*(\d+)', line)
            if match:
                steps.append(int(match[1]))
                current = float(line.split('t =')[1].split('|')[0])
                if current <= lastTime:
                    process.kill()
                    raise RuntimeError('No progress between Fortran outputs')
                lastTime = current
            if match or 'Total cpu time' in line or 'error' in line.lower():
                print(root.name, line.strip(), flush=True)
            if time.perf_counter() - clock > 60 or 'nan' in line.lower().split():
                process.kill()
                raise RuntimeError('Non-finite or stalled NDSPMHD fixture')
        if process.wait() or len(steps) != 11:
            raise RuntimeError(f'Check {root}/solver.log, found {steps}')
    wall = time.perf_counter() - clock
    timing = dict(steps=steps, seconds=wall, msPerStep=1000 * wall / steps[-1])
    (root / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
    print(timing, flush=True)
    return steps


def capture(root, steps):
    snapshots = []
    for i, step in enumerate(steps):
        fields = readDump(root / f'mshk1_{i:05d}.dat')
        n = fields['n']
        if fields['time'] != i * .01 or not np.all(fields['kind'][:n] == 0):
            raise ValueError('Wrong dump time or particle types')
        snapshots.append({k: a[:n] if isinstance(a, np.ndarray) else a for k, a in fields.items()})
    np.savez(root / 'dumps.npz', step=steps, **{k: np.stack([row[k] for row in snapshots]) for k in snapshots[0]})
    if (root / 'accepted.bin').is_file():
        data = np.memmap(root / 'accepted.bin', dtype='<f8', mode='r').reshape(steps[-1] + 1, 5 + n * len(TRACE))
        if not np.array_equal(data[steps, 0], np.arange(11) * .01):
            raise ValueError('Diagnostic step and public dump clocks differ')
        np.savez(root / 'trace.npz', **dict(zip(('time', 'dt', 'dtCourant', 'dtForce', 'dtAV'), data[:, :5].T,
                                                 strict=True)),
                 **{key: data[:, 5 + j*n:5 + (j+1)*n] for j, key in enumerate(TRACE)})


def render(root):
    from brio_wu_plot import BrioWuProfiles
    from warpSPH.runner.media import encodeFrames
    frames = BrioWuProfiles(root, {}, paper=True)
    frames.caseTitle = 'NDSPMHD v2.1   /   Brio–Wu'
    try:
        with np.load(root / 'dumps.npz') as fields:
            for i, t in enumerate(fields['time']):
                frame = {k: fields[k][i] for k in ('x', 'rho', 'p', 'vx', 'vy', 'By', 'u')}
                frames.draw(frame, t, int(fields['step'][i]))
    finally:
        frames.close()
    if not encodeFrames(str(root), framerate=4, gif=False):
        raise RuntimeError('Unable to encode reference movie')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, default='mshk1')
    args = parser.parse_args()
    clean = args.exportRoot / 'release'
    trace = args.exportRoot / 'diagnostic'
    for root in (clean, trace):
        build(root, args.archives, root == trace, args.case)
        capture(root, run(root))
        render(root)
    for path in clean.glob('mshk1_*.dat'):
        if path.read_bytes() != (trace / path.name).read_bytes():
            raise RuntimeError(f'Trace altered {path.name}')
    print('All eleven release and diagnostic dumps are byte-identical.', flush=True)


if __name__ == '__main__':
    main()
