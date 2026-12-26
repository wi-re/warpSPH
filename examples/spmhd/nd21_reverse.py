"""Test the release stepper on CUDA states, with a byte-exact self-replay first."""
import argparse
import filecmp
import json
from pathlib import Path
import shutil

import numpy as np

from decks import configuration
from nd21_2d_reference import BRIO2D, CLOCKS, LOOP, build, capture, render, traceColumns
from nd21_reference import run
from replay_cuda import compare, openReference, referenceRow
from validate_nd21_2d import checkConfiguration, checkPublic, checkTrace

DECKS = {d.key: d for d in (BRIO2D, LOOP)}


def addRestore(src):
    """Read exactly the recorder layout before time advances, without touching step()."""
    path = src/'evolve.f90'
    text = path.read_text()
    signature = 'subroutine capture_nd21\n'
    start = text.index(signature)
    record = text[start:text.index('end subroutine capture_nd21', start)]
    if record.count('write(73)') != 1 or text.count('    time = time + dt') != 1:
        raise ValueError('Unexpected v2.1 recorder or step loop')
    restore = record.replace(signature, 'subroutine restore_nd21\n').replace('write(73)', 'read(74)')
    text = text.replace(" call cpu_time(t_start)", """ open(74,file='inputs.bin',access='stream',form='unformatted',status='old',action='read')
 call cpu_time(t_start)""")
    text = text.replace('    time = time + dt', '    call restore_nd21\n    time = time + dt')
    text = text.replace(' close(73)', ' close(74)\n close(73)')
    path.write_text('! Modified by warpSPH on 2026-12-26 for isolated reverse replay.\n' +
                    text + '\n' + restore + 'end subroutine restore_nd21\n')


def pack(path, deck, history, shape, n):
    """Transpose one field at a time into the Fortran recorder's step-major layout."""
    target = np.memmap(path, dtype='<f8', mode='w+', shape=shape)
    for i, key in enumerate(CLOCKS):
        target[:, i] = history[key]
    for j, key in enumerate(traceColumns(deck)):
        start = len(CLOCKS) + j*n
        target[:, start:start+n] = history[key]
    target.flush()
    return target


def score(actual, source, deck, n):
    """Row zero is the release's own initialization. Score every subsequent row."""
    config = configuration(deck.key)
    peaks = {}
    for i in range(1, len(source)):
        groups = compare(referenceRow(actual[i], n, deck), referenceRow(source[i], n, deck), config)
        for group, fields in groups.items():
            measure = 'peak' if group == 'clocks' else 'scaled'
            best = peaks.setdefault(group, {})
            for key, data in fields.items():
                if key not in best or data[measure] > best[key][measure]:
                    best[key] = dict(step=i, **data)
    return peaks


def checkSchedule(steps, outputs):
    if not np.array_equal(steps, outputs):
        raise ValueError('Replay output indices differ from the supplied trajectory')


def replay(deck, archives, reference, candidate, root):
    checkConfiguration(json.loads((candidate/'case.json').read_text()), deck)
    public = checkPublic(reference, deck)
    raw, outputs, n = openReference(reference, deck)
    own, other = root/'self', root/'reverse'
    build(own, archives, deck, True, diagnosticHook=addRestore)
    (own/'inputs.bin').symlink_to((reference/'diagnostic/accepted.bin').resolve())
    steps = run(own, deck, binary='2DSPMHD', timeout=600.)
    checkSchedule(steps, outputs)
    if not filecmp.cmp(own/'accepted.bin', own/'inputs.bin', shallow=False):
        raise ValueError('Self-replay changed the recorded trajectory')
    for i in range(len(steps)):
        filename = f'{deck.name}_{i:05d}.dat'
        if not filecmp.cmp(own/filename, reference/'release'/filename, shallow=False):
            raise ValueError(f'Self-replay changed {filename}')
    print('PASS self-replay, all trace bytes and public dumps match', flush=True)
    render(own, deck, steps, public, label='NDSPMHD self-replay')
    other.mkdir()
    for name in ('2DSPMHD', deck.name+'.in', *(['mshk1.shk'] if deck == BRIO2D else [])):
        shutil.copy2(own/name, other/name)
    with np.load(candidate/'trace.npz') as trace, np.load(candidate/'dumps.npz') as dumps:
        checkTrace(trace, dumps, deck)
        checkSchedule(dumps['step'], outputs)
        if not np.array_equal(public['kind'], dumps['kind']):
            raise ValueError('Mismatched particle kinds')
        inputs = pack(other/'inputs.bin', deck, trace, raw.shape, n)
    steps = run(other, deck, binary='2DSPMHD', timeout=600.)
    checkSchedule(steps, outputs)
    dumps = capture(other, steps, deck)
    render(other, deck, steps, dumps, label='NDSPMHD from CUDA')
    path = other/'accepted.bin'
    if path.stat().st_size != raw.nbytes:
        raise ValueError('Unexpected replay length')
    actual = np.memmap(path, dtype='<f8', mode='r', shape=raw.shape)
    results = dict(case=deck.key, steps=len(raw)-1, selfExact=True, outputs=len(steps),
                   peaks=score(actual, inputs, deck, n))
    (root/'scores.json').write_text(json.dumps(results, allow_nan=False, indent=2)+'\n')
    for key, fields in results['peaks'].items():
        measure = 'peak' if key == 'clocks' else 'scaled'
        worst = max(fields, key=lambda k: fields[k][measure])
        print(key, worst, fields[worst], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=DECKS, required=True)
    for name in ('archives', 'reference', 'candidate', 'exportRoot'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    replay(DECKS[args.case], args.archives, args.reference, args.candidate, args.exportRoot)
