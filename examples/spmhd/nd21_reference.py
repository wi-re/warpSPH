"""Build and capture the pinned NDSPMHD v2.1 shock tubes.

Only the diagnostic build writes the internal state at each accepted step.
The public dumps of the pristine executable are the benchmark authority.
"""
import argparse
from dataclasses import dataclass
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

@dataclass(frozen=True)
class Shock:
    name: str
    directory: str
    title: str
    psep: float
    courant: float
    gamma: float
    bx: float
    end: float
    interval: float
    imhd: int = 11

    @property
    def path(self):
        return Path('ndspmhd-examples/MHD') / self.directory

    @property
    def times(self):
        return np.arange(round(self.end/self.interval) + 1) * self.interval

    @property
    def fields(self):
        base = ('rho', 'p', 'vx', 'vy', 'By', 'u')
        return base + ('vz', 'Bz') if self.name == 'mshk3' else base


BRIO = Shock('mshk1', 'test1-1.5Dbriowu-shock', 'Brio–Wu', .000705, .3, 2., .75, .1, .01)
RYU = Shock('mshk3', 'test2-1.75Dmhd-shock', 'Ryu–Jones', .001485, .3, 1.666667, .5641896, .2, .01)
TOTH = Shock('mshk7', 'test3-1.5Dtoth-strong-mhdshock', 'Tóth', .005, .2, 1.66666667, 1.410474, .08, .005, 1)

# Retain the original control names for the Brio–Wu fixture.
SHOCKS = {}
CASES = {}
for shock in (BRIO, RYU, TOTH):
    for control, spacing, courant in (('', 1., 1.), ('half-courant', 1., .5), ('coarse', 2., 1.), ('fine', .5, 1.)):
        key = shock.name if not control else control if shock == BRIO else f'{shock.name}-{control}'
        SHOCKS[key] = shock
        CASES[key] = (shock.psep * spacing, shock.courant * courant)


for key in tuple(CASES):
    if SHOCKS[key] != BRIO:
        suffix = '-direct' if SHOCKS[key] == TOTH else '-morris'
        SHOCKS[key + suffix] = SHOCKS[key]
        CASES[key + suffix] = CASES[key]


RESISTIVITY_CONTROLS = {'off': (0., 0), 'fixed': (.5, 0), 's1': (0., 1), 's2': (0., 2), 's3': (0., 3)}
SHOCK_RESISTIVITY = {f'{RYU.name}-ar-{tag}': values for tag, values in RESISTIVITY_CONTROLS.items()}
for key in SHOCK_RESISTIVITY:
    SHOCKS[key] = RYU
    CASES[key] = CASES[RYU.name]


def evolvesRatio(case):
    return SHOCKS[case].imhd == 1 and not case.endswith('-direct')


COLUMNS = 'x vx vy vz h rho u m alpha alphaU alphaB Bx By Bz psi p divV divB curlX curlY curlZ gradh dvx dvy dvz'.split()
STATE = 'x m rho h vx vy Bx By u alpha gradh'.split()
TRACE = STATE + 'dvx dvy dbx dby den dalpha drho dh'.split()


def record(stream):
    size, = struct.unpack('<I', stream.read(4))
    payload = stream.read(size)
    if len(payload) != size or stream.read(4) != struct.pack('<I', size):
        raise ValueError('Incomplete gfortran record')
    return payload


def readDump(path, shock=BRIO):
    """Read only the FP64 1D Cartesian MHD format in v2.1 readwrite_dumps.f90."""
    with path.open('rb') as f:
        header = record(f)
        t, n, total, gamma, hfact, ndim, nv, nc, layout, boundary = struct.unpack_from('<diiddiiiii', header)
        expectedBoundary = 2 if shock == BRIO else 1
        if ((gamma, hfact, ndim, nv, nc, layout, boundary) != (shock.gamma, 1.2, 1, 3, 25, 2, expectedBoundary)
                or not 0 < n <= total or (shock != BRIO and n != total)):
            raise ValueError(f'Unexpected {shock.name} header in {path}')
        fields = {name: np.frombuffer(record(f), '<f8') for name in COLUMNS}
        fields['kind'] = np.frombuffer(record(f), '<i4')
        if f.read(1) or any(len(col) != total for col in fields.values()):
            raise ValueError('Unexpected particle count or trailing data')
    return dict(fields, time=t, n=n)


EXTRA = 'vz Bz alphaB dvz dbz dalphaB'.split()


def columns(shock):
    return TRACE if shock == BRIO else TRACE + EXTRA


def instrument(path, shock, *, planar=False, conductivity=False):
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
    if shock != BRIO:
        source = source.replace('dhdt(:n)', 'dhdt(:n), &\n     vel(3,:n), Bevol(3,:n), alpha(3,:n), '
                               'force(3,:n), dBevoldt(3,:n), daldt(3,:n)')
    if planar:
        source = source.replace('subroutine capture_nd21\n use part', 'subroutine capture_nd21\n use derivB\n use part')
        source = source.replace('daldt(3,:n)', 'daldt(3,:n), &\n     x(2,:n), psi(:n), dpsidt(:n), divB(:n), '
                                'gradpsi(1,:n), gradpsi(2,:n), gradpsi(3,:n)')
    if conductivity:
        if not planar:
            raise ValueError('Conductivity tracing requires the planar history')
        source = source.replace('gradpsi(3,:n)', 'gradpsi(3,:n), alpha(2,:n), daldt(2,:n)')
    path.write_text(source)


def resistivityLabel(minimum, switch):
    if switch:
        return f'AR switch {switch}'
    if minimum:
        return f'Fixed AR {minimum:g}'
    return 'AR off'


def resistivityInputs(text, settings, *, originalSwitch):
    for key, expected, value in zip(('alphaBmin', 'iavlimB'), (0., originalSwitch), settings, strict=True):
        pattern = rf'(?m)^( *{key} *= *)(\S+)'
        tokens = re.findall(pattern, text)
        if len(tokens) != 1 or float(tokens[0][1]) != expected:
            raise ValueError(f'Unexpected original {key}')
        if value != expected:
            text = re.sub(pattern, rf'\g<1>{value}', text)
    return text


def inputs(text, case):
    """Apply the selected control to the frozen archived inputs."""
    if case in SHOCK_RESISTIVITY:
        return resistivityInputs(text, SHOCK_RESISTIVITY[case], originalSwitch=2)
    if case.endswith('-morris'):
        baseline = inputs(text, case.removesuffix('-morris'))
        changed, count = re.subn(r'(?m)^( *imagforce *= *)2(?=\s)', r'\g<1>5', baseline)
        if count != 1:
            raise ValueError('Expected one imagforce = 2 in mshk3.in')
        return changed
    if case.endswith('-direct'):
        baseline = inputs(text, case.removesuffix('-direct'))
        changed, count = re.subn(r'(?m)^( *imhd *= *)1(?=\s)', r'\g<1>11', baseline)
        if count != 1:
            raise ValueError('Expected one imhd = 1 in mshk7.in')
        return changed
    if case == SHOCKS[case].name:
        return text
    key = 'C_cour' if case.endswith('half-courant') else 'psep'
    psep, courant = CASES[case]
    value = courant if key == 'C_cour' else psep
    changed, count = re.subn(rf'(?m)^( *{key} *= *)[^ ]+', rf'\g<1>{value}', text)
    if count != 1:
        raise ValueError(f'Missing or duplicate {key} in {SHOCKS[case].name}.in')
    return changed


def unpack(root, archives):
    root.mkdir(parents=True, exist_ok=False)
    for name, digest in ARCHIVES.items():
        path = archives / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Wrong release archive {name}')
        with tarfile.open(path) as tar:
            tar.extractall(root, filter='data')


def reuseBinary(root, previous, casePath, binary):
    """Reuse a binary built from the same archived setup and frozen sources."""
    setupBinary = casePath / binary
    original = previous / binary
    if (not original.is_file() or not (previous / setupBinary).is_file()
            or original.read_bytes() != (previous / setupBinary).read_bytes()):
        raise ValueError(f'Reused binary must come from the same {casePath.name} setup')
    release = Path('ndspmhd')
    sources = [release / 'Makefile', casePath / 'Makefile']
    sources.extend(path.relative_to(root) for path in (root / release / 'src').rglob('*') if path.is_file())
    for source in sources:
        if not (previous / source).is_file() or (root / source).read_bytes() != (previous / source).read_bytes():
            raise ValueError(f'Reused binary has different frozen {source}')
    for name in (binary, 'build.log'):
        shutil.copy2(previous / name, root / name)
    shutil.copy2(root / binary, root / setupBinary)
    (root / 'binary-source.txt').write_text(str(previous.resolve()) + '\n')


def build(root, archives, diagnostic, case, *, reuseBuild=None):
    unpack(root, archives)
    shock = SHOCKS[case]
    if diagnostic:
        instrument(root / 'ndspmhd/src/evolve.f90', shock)
    binary = '1DSPMHD'
    if reuseBuild is None:
        env = dict(os.environ, NDSPMHD_DIR=str((root / 'ndspmhd').resolve()), SYSTEM='gfortran')
        with (root / 'build.log').open('w') as f:
            subprocess.run(['make', '1D'], check=True, cwd=root / shock.path, env=env, stdout=f, stderr=subprocess.STDOUT)
        shutil.copy2(root / shock.path / binary, root / binary)
    else:
        reuseBinary(root, reuseBuild, shock.path, binary)
    for name in (shock.name + '.in', shock.name + '.shk'):
        shutil.copy2(root / shock.path / name, root / name)
    if case != shock.name:
        path = root / (shock.name + '.in')
        path.write_text(inputs(path.read_text(), case))


def run(root, shock, *, binary='1DSPMHD', timeout=60.):
    clock = time.perf_counter()
    env = dict(os.environ, GFORTRAN_UNBUFFERED_ALL='1')
    if shock.name == 'mrotor':
        # setup_rotor2D_mhd does not write disk vz. Fresh glibc mappings
        # keep its untouched bytes reproducible across the two binaries.
        env['MALLOC_MMAP_THRESHOLD_'] = '1'
        (root/'environment.txt').write_text('MALLOC_MMAP_THRESHOLD_=1\n')
    with (root / 'solver.log').open('w') as log, subprocess.Popen(
        ['./' + binary, shock.name + '.in'], cwd=root, env=env, text=True, stdout=subprocess.PIPE,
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
            if time.perf_counter() - clock > timeout or 'nan' in line.lower().split():
                process.kill()
                raise RuntimeError('Non-finite or stalled NDSPMHD fixture')
        if process.wait() or len(steps) != len(shock.times):
            raise RuntimeError(f'Check {root}/solver.log, found {steps}')
    wall = time.perf_counter() - clock
    timing = dict(steps=steps, seconds=wall, msPerStep=1000 * wall / steps[-1])
    (root / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
    print(timing, flush=True)
    return steps


def capture(root, steps, shock, case):
    snapshots = []
    for i, step in enumerate(steps):
        fields = readDump(root / f'{shock.name}_{i:05d}.dat', shock)
        n = fields['n']
        if fields['time'] != shock.times[i] or not np.isin(fields['kind'][:n], (0, 1)).all():
            raise ValueError('Wrong dump time or particle types')
        snapshots.append({k: a[:n] if isinstance(a, np.ndarray) else a for k, a in fields.items()})
    np.savez(root / 'dumps.npz', step=steps, **{k: np.stack([row[k] for row in snapshots]) for k in snapshots[0]})
    keys = columns(shock)
    if (root / 'accepted.bin').is_file():
        data = np.memmap(root / 'accepted.bin', dtype='<f8', mode='r').reshape(steps[-1] + 1, 5 + n * len(keys))
        if not np.array_equal(data[steps, 0], shock.times):
            raise ValueError('Diagnostic step and public dump clocks differ')
        trace = dict(zip(('time', 'dt', 'dtCourant', 'dtForce', 'dtAV'), data[:, :5].T, strict=True))
        trace.update({key: data[:, 5 + j*n:5 + (j+1)*n] for j, key in enumerate(keys)})
        if evolvesRatio(case):
            for k in ('Bx', 'By', 'Bz'):
                trace[k + 'OverRho'] = trace[k]
                trace[k] = trace[k] * trace['rho']
        np.savez(root / 'trace.npz', **trace)


def render(root, shock, *, case=None):
    from brio_wu_plot import BrioWuProfiles
    from warpSPH.runner.media import encodeFrames
    frames = BrioWuProfiles(root, {}, paper=True, tube=shock.name)
    frames.caseTitle = f'NDSPMHD v2.1   /   {shock.title}'
    if case in SHOCK_RESISTIVITY:
        frames.caseTitle += '   /   ' + resistivityLabel(*SHOCK_RESISTIVITY[case])
    try:
        with np.load(root / 'dumps.npz') as fields:
            for i, t in enumerate(fields['time']):
                frame = {k: fields[k][i] for k in ('x', *shock.fields)}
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
    parser.add_argument('--reuseBuild', type=Path,
                        help='Reuse both binaries from a completed reference capture with the same setup')
    args = parser.parse_args()
    shock = SHOCKS[args.case]
    clean = args.exportRoot / 'release'
    trace = args.exportRoot / 'diagnostic'
    for root in (clean, trace):
        reuse = args.reuseBuild / root.name if args.reuseBuild is not None else None
        build(root, args.archives, root == trace, args.case, reuseBuild=reuse)
        capture(root, run(root, shock), shock, args.case)
        render(root, shock, case=args.case)
    for path in clean.glob(shock.name + '_*.dat'):
        if path.read_bytes() != (trace / path.name).read_bytes():
            raise RuntimeError(f'Trace altered {path.name}')
    print(f'All {len(shock.times)} release and diagnostic dumps are byte-identical.', flush=True)


if __name__ == '__main__':
    main()
