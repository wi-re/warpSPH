"""Prepare and compare stock and instrumented Phantom v1.0 wave decks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import selectors
import shutil
import subprocess
import tarfile
import time

import numpy as np

from phantom_frames import WaveFrames
from phantom_reference import _readRecords, readPhantomDump, readRuntimeOptions, scorePhantomWave
from phantom_seed_setup import checkSeedSetup, seedRuntimeDeck, seedRuntimeOptions
from phantom_trace import readTrace
from nd21_reference import record
from seed_controls import scoreSeed, seedSigma
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.spmhd_phantom import phantomWaveGeometry, phantomWaveResolution


_ENV = dict(os.environ, OMP_NUM_THREADS='1', OMP_STACKSIZE='512M', GFORTRAN_UNBUFFERED_ALL='1')
_CLOCK = re.compile(r' t =\s+([0-9.E+-]+)\s+dt =\s+([0-9.E+-]+)')
_CHECKED_RUNTIME = ('alpha', 'alphamax', 'alphau', 'alphaB', 'tolh', 'hfact', 'C_cour', 'C_force')


def _run(executable, directory, name, verb, *, evolution):
    accepted = []
    start = last = time.perf_counter()
    with (directory/(verb+'.log')).open('w', buffering=1) as log, subprocess.Popen(
            [str(executable), name], cwd=directory, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, env=_ENV) as proc, selectors.DefaultSelector() as watcher:
        watcher.register(proc.stdout, selectors.EVENT_READ)
        pending = b''
        try:
            while True:
                if not watcher.select(timeout=20.):
                    raise RuntimeError(f'No progress from {directory}')
                data = os.read(proc.stdout.fileno(), 65536)
                if not data:
                    if pending:
                        log.write(pending.decode(errors='replace')+'\n')
                    break
                *lines, pending = (pending+data).split(b'\n')
                for raw in lines:
                    line = raw.decode(errors='replace')
                    log.write(line+'\n')
                    match = _CLOCK.match(line)
                    if match:
                        t, dt = map(float, match.groups())
                        if not np.isfinite((t, dt)).all() or dt <= 0. or (accepted and t <= accepted[-1][0]):
                            raise RuntimeError(f'Invalid Phantom step: {line}')
                        accepted.append((t, dt))
                        last = time.perf_counter()
                    lower = line.lower()
                    if not evolution or match or any(k in lower for k in
                                                      ('dump written', 'wall time', 'warning', 'alpha')):
                        print(directory.parent.name, directory.name, line.strip(), flush=True)
                    if any(k in lower for k in ('fatal error', 'non-finite', 'segmentation fault',
                                                'floating-point exception', 'velocity alarm')):
                        raise RuntimeError(line)
                if evolution and time.perf_counter()-last > 20.:
                    raise RuntimeError(f'Phantom time failed to advance in {directory}')
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            raise RuntimeError(f'Phantom failed in {directory}')
    return time.perf_counter()-start, accepted


def _prepare(case, name, dst, archive, setup, seedOptions=None):
    alfvenArchive = case.startswith(('alfven', 'seed'))
    modePath = 'mhd/alfven' if alfvenArchive else 'mhd/linwaves'
    if case.startswith('slow'):
        modePath += '/slow'
    archived = dst/'archived'
    archived.mkdir(parents=True)
    for suffix in (('in',) if alfvenArchive else ('setup', 'in', 'columns')):
        path = f'{name}.{suffix}'
        with archive.extractfile(f'{modePath}/{path}') as src:
            (archived/path).write_bytes(src.read())
    directory = dst/'setup'
    directory.mkdir()
    runtime = (archived/f'{name}.in').read_text()
    if alfvenArchive:
        nx = phantomWaveResolution(case)
        selection = 'iselect = 5\nrotated = F' if seedOptions else 'iselect = 0\nrotated = T'
        (directory/f'{name}.setup').write_text(
            f'{selection}\nnx = {nx}\ngamma = 1.6666666666666667\n')
        dumpfile = readRuntimeOptions(archived/f'{name}.in')['dumpfile']
        if nx == 32 and dumpfile == f'{name}_00005':
            runtime = runtime.replace(dumpfile, f'{name}_00000.tmp', 1)
        elif dumpfile != f'{name}_00000.tmp':
            raise ValueError(f'Unexpected Alfvén archive startup dump name in {case}')
        if seedOptions:
            runtime = seedRuntimeDeck(runtime, seedOptions)
    else:
        for suffix in ('setup', 'columns'):
            shutil.copyfile(archived/f'{name}.{suffix}', directory/f'{name}.{suffix}')
        restart = f'{name}_00010'
        if runtime.count(restart) != 1:
            raise ValueError(f'Unexpected linear-wave restart name in {case}')
        runtime = runtime.replace(restart, f'{name}_00000.tmp')
    inputPath = directory/f'{name}.in'
    inputPath.write_text(runtime)
    _run(setup, directory, name, 'setup', evolution=False)
    inputPath.rename(directory/f'{name}.generated.in')
    inputPath.write_text(runtime)


def _checkSetup(case, name, directory, seedOptions=None):
    inputPath = directory/f'{name}.in'
    expected = readRuntimeOptions(inputPath)
    generated = readRuntimeOptions(directory/f'{name}.generated.in')
    if seedOptions:
        for key, value in seedOptions.items():
            if float(expected[key]) != value:
                raise ValueError(f'Existing setup has {key}={expected[key]}, expected {value} in {case}')
    for key in seedOptions or _CHECKED_RUNTIME:
        if float(generated[key]) != float(expected[key]):
            raise ValueError(f'Phantom setup rewrote {key} in {case}')
    path = directory/f'{name}_00000.tmp'
    header, _, small = _readRecords(path)
    for key in ('alpha', 'alphau', 'alphaB', 'tolh', 'hfact', 'C_cour', 'C_force'):
        if header[key] != [float(expected[key])]:
            raise ValueError(f'Phantom setup header disagrees with the input for {key} in {case}')
    snap = readPhantomDump(path)
    nx = phantomWaveResolution(case)
    shape = phantomWaveGeometry(nx)
    if small or snap['time'] != 0. or len(snap['x']) != math.prod(shape):
        raise ValueError(f'Unexpected startup snapshot in {case}')
    if seedOptions:
        checkSeedSetup(snap, header, nx, seedOptions)
    summary = dict(shape=shape, particles=len(snap['x']), massPerParticle=snap['mass'],
                   options={key: float(expected[key]) for key in
                            ('alpha', 'alphamax', 'alphau', 'alphaB', 'tolh', 'hfact', 'tmax', 'dtmax',
                             'C_cour', 'C_force', 'psidecayfac', 'overcleanfac')},
                   setupDumpSHA256=hashlib.sha256(path.read_bytes()).hexdigest())
    if seedOptions:
        summary['options'].update(seedOptions)
    (directory/'verification.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def _snapshots(name, dst, end, interval):
    schedule = np.linspace(0., end, round(end/interval)+1)
    snapshots = [readPhantomDump(dst/f'{name}_{i:05d}') for i in range(len(schedule))]
    np.testing.assert_allclose([snap['time'] for snap in snapshots], schedule, atol=1.e-7, rtol=0.)
    return snapshots


def _score(case, snapshot):
    if case.startswith('seed'):
        return scoreSeed(snapshot)
    if case.startswith('alfven'):
        from phantom_alfven import scoreAlfvenWave
        return scoreAlfvenWave(snapshot)
    return scorePhantomWave(snapshot, case)


def _render(case, dst, label, snapshots, accepted, cleanSigma=None):
    times = np.array([0., *(time for time, dt in accepted)])
    render = WaveFrames(dst, case, label, cleanSigma=cleanSigma)
    try:
        for snap in snapshots:
            row = dict(zip('xyz', snap['x'].T, strict=True), rho=snap['rho'], time=snap['time'])
            if 'B' in snap:
                row.update(zip(('Bx', 'By', 'Bz'), snap['B'].T, strict=True))
            if case.startswith('seed'):
                row.update(phi=snap['psi'], h=snap['h'])
            # The public output index differs from the integrator step.
            step = int(np.argmin(abs(times-snap['time'])))
            if abs(times[step]-snap['time']) > 5.1e-5:
                raise ValueError(f'No matching Phantom step for {dst} at t={snap["time"]}')
            render.draw(row, step)
    finally:
        render.close()
    if not encodeFrames(str(dst), framerate=4, gif=False):
        raise RuntimeError(f'Failed to encode {dst}')


def _evolve(case, name, dst, binary, label, end, interval, seedOptions=None, cleanSigma=None):
    dst.mkdir()
    for suffix in ('.in', '.columns', '.setup', '_00000.tmp'):
        path = name+suffix
        source = dst.parent/'setup'/path
        if suffix != '.columns' or source.exists():
            shutil.copyfile(source, dst/path)
    runtime = dst/f'{name}.in'
    shutil.copyfile(runtime, dst/f'{name}.input.in')
    wall, accepted = _run(binary, dst, runtime.name, 'progress', evolution=True)
    np.testing.assert_allclose(accepted[-1][0], end, atol=5.1e-5, rtol=0.)
    runtimeBefore, runtimeAfter = map(readRuntimeOptions, (dst/f'{name}.input.in', runtime))
    for key in seedOptions or _CHECKED_RUNTIME:
        np.testing.assert_allclose(float(runtimeAfter[key]), float(runtimeBefore[key]), atol=0., rtol=1.e-6)
    snapshots = _snapshots(name, dst, end, interval)
    if seedOptions and any(snap['small'] for snap in snapshots):
        raise ValueError(f'Seeded divergence frames require full dumps in {dst}')
    _render(case, dst, label, snapshots, accepted, cleanSigma)
    stats = dict(steps=len(accepted), wallSeconds=wall, msPerStep=1000.*wall/len(accepted),
                 options={k: runtimeAfter[k] for k in seedOptions or ('alpha', 'alphamax', 'alphau', 'alphaB', 'tolh')},
                 snapshots=[_score(case, snapshot) for snapshot in snapshots])
    (dst/'timing.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    print(case, label, f'{len(accepted)} steps, {wall:.3f} s, {stats["msPerStep"]:.3f} ms/step', flush=True)
    return snapshots, accepted, stats


def _verifyPair(name, dst, snapshots, accepted):
    stock = dst/'stock'
    traced = dst/'instrumented'
    payloadHashes = []
    for i in range(len(snapshots)):
        filename = f'{name}_{i:05d}'
        hashes = []
        for directory in (stock, traced):
            with (directory/filename).open('rb') as stream:
                digest = hashlib.sha256(record(stream))
                record(stream)  # The build name and wall clock are written here.
                digest.update(stream.read())
            hashes.append(digest.hexdigest())
        if hashes[0] != hashes[1]:
            raise ValueError(f'Instrumented dump differs from stock Phantom: {traced/filename}')
        payloadHashes.append(hashes[0])

    count = len(snapshots[0]['x'])
    trace = readTrace(traced/'accepted.bin', count)
    np.testing.assert_allclose(trace['time'][1:], np.asarray(accepted)[:, 0], atol=5.1e-5, rtol=0.)
    np.testing.assert_allclose(trace['dt'][1:], np.asarray(accepted)[:, 1], atol=5.1e-6, rtol=0.)
    if (trace['h'] <= 0.).any() or (trace['u'] <= 0.).any():
        raise ValueError(f'Invalid smoothing length or energy in {traced}')
    dumpSteps = []
    for snap in snapshots:
        nearest = np.argmin(abs(trace['time']-snap['time']))
        np.testing.assert_allclose(trace['time'][nearest], snap['time'], atol=1.e-7, rtol=0.)
        dumpSteps.append(int(nearest))
        for axis, x in zip('xyz', snap['x'].T, strict=True):
            np.testing.assert_array_equal(trace[axis][nearest].astype(x.dtype), x)
        np.testing.assert_array_equal(trace['h'][nearest].astype(np.float32), snap['h'])
        if 'v' in snap:
            for axis, component in zip('xyz', snap['v'].T, strict=True):
                np.testing.assert_array_equal(trace['v'+axis][nearest], component)
            np.testing.assert_array_equal(trace['u'][nearest], snap['u'])
            np.testing.assert_array_equal(trace['phi'][nearest], snap['psi'])
    divergencePath = traced/'force-divergence.bin'
    direct = np.memmap(divergencePath, mode='r', dtype='<f8').reshape(len(trace['time']), 2, count)
    if not np.isfinite(direct).all():
        raise ValueError(f'Non-finite force-stage divergence in {traced}')
    maxDivergence = np.abs(direct).max(axis=(0, 2))
    return dict(matchingDumps=len(snapshots), acceptedTraceRows=len(trace['time']),
                payloadHashes=payloadHashes, traceIndices=dumpSteps,
                maxForceStageDivergence=dict(cleaning=float(maxDivergence[0]),
                                             symmetric=float(maxDivergence[1])))


def _existingEvidence(name, directory, end, interval):
    stats = json.loads((directory/'timing.json').read_text())
    lines = (directory/'progress.log').read_text().splitlines()
    accepted = [tuple(map(float, match.groups())) for line in lines if (match := _CLOCK.match(line))]
    if len(accepted) != stats['steps']:
        raise ValueError(f'Clock count differs from the saved timing in {directory}')
    return _snapshots(name, directory, end, interval), accepted, stats


def main():
    cases = [f'{mode}{resolution}' for resolution in (16, 22, 32) for mode in ('fast', 'slow')]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='Pinned phantom-mhd-examples.tar.gz')
    parser.add_argument('--phantom-source', type=Path, required=True, help='Built, unmodified v1.0 release')
    parser.add_argument('--instrumented', type=Path, help='Built Phantom with phantom_trace.py instrumentation')
    parser.add_argument('--alfven-setup', type=Path, help='Setup-only build with the nonlinear wave speed assigned')
    parser.add_argument('--seed-setup', type=Path, help='Setup-only build for the divergence seed')
    parser.add_argument('--seed-mode', choices=('off', 'wave', 'damped'), default='damped')
    parser.add_argument('--courant', type=float, choices=(.3, .15), default=.3, help='Seed cases only')
    parser.add_argument('--exportRoot', type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--evolve', action='store_true', help='Run stock and instrumented, then verify')
    action.add_argument('--verify-only', action='store_true', help='Recheck completed runs with no new evolution')
    oblique = [f'alfven{resolution}' for resolution in (16, 22, 32)]
    parser.add_argument('--case', nargs='+', default=cases, choices=[*cases, *oblique, 'seed16', 'seed32'])
    parser.add_argument('--summary', type=Path, help='Summary file, relative to --exportRoot by default')
    options = parser.parse_args()
    if options.evolve and options.instrumented is None:
        parser.error('--evolve requires --instrumented')
    _, hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
    root = options.exportRoot.resolve()
    root.mkdir(parents=True, exist_ok=True)
    setup = options.phantom_source.resolve()/'bin'/'phantomsetup'
    binary = setup.with_name('phantom')
    instrumented = options.instrumented.resolve() if options.instrumented else None
    cleanSigma = seedSigma(options.seed_mode)
    report = {}
    with tarfile.open(options.archive) as archive:
        for case in options.case:
            seedOptions = seedRuntimeOptions(cleanSigma, options.courant) if case.startswith('seed') else None
            name = f'wave{phantomWaveResolution(case)}'
            dst = root/case
            if not (dst/'setup'/f'{name}_00000.tmp').is_file():
                if options.verify_only:
                    raise ValueError(f'Missing setup evidence for {case}')
                selectedSetup = setup
                if seedOptions:
                    if options.seed_setup is None:
                        parser.error(f'Preparing a fresh {case} requires --seed-setup')
                    selectedSetup = options.seed_setup.resolve()
                elif case.startswith('alfven'):
                    if options.alfven_setup is None:
                        parser.error(f'Preparing a fresh {case} requires --alfven-setup')
                    selectedSetup = options.alfven_setup.resolve()
                _prepare(case, name, dst, archive, selectedSetup, seedOptions)
            report[case] = _checkSetup(case, name, dst/'setup', seedOptions)
            end = report[case]['options']['tmax']
            interval = report[case]['options']['dtmax']
            if options.evolve:
                _, _, report[case]['stock'] = _evolve(case, name, dst/'stock', binary, 'Phantom v1.0',
                                                       end, interval, seedOptions, cleanSigma)
                snapshots, accepted, report[case]['instrumented'] = _evolve(
                    case, name, dst/'instrumented', instrumented, 'Phantom v1.0 with rate trace',
                    end, interval, seedOptions, cleanSigma)
            elif options.verify_only:
                _, _, report[case]['stock'] = _existingEvidence(name, dst/'stock', end, interval)
                snapshots, accepted, report[case]['instrumented'] = _existingEvidence(
                    name, dst/'instrumented', end, interval)
            if options.evolve or options.verify_only:
                report[case]['verification'] = _verifyPair(name, dst, snapshots, accepted)
    summary = 'verification.json' if options.verify_only else 'evolution.json' if options.evolve else 'setup.json'
    (root/(options.summary or summary)).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
