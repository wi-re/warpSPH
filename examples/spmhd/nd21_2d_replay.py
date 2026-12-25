"""Replay isolated NDSPMHD v2.1 steps from the accepted Fortran trace."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from nd21_2d import sample
from nd21_2d_reference import CASES, CLOCKS, HISTORY
from validate_nd21_2d import STATE, metric
from warpSPH.modules.spmhd.nd21_2d import ND21Rates2D
from warpSPH.sample.nd21_2d import sampleND21
from warpSPH.schemes.experimental.nd21_2d import initializeND21, nd21Step
from warpSPH.systems.nd21_2d import ND21State2D, ND21System2D, nd21Config2D


TIMES = (.15, .2, .25, .4, .5, .75, .9)


def readTrace(reference, deck):
    diagnostic = reference / 'diagnostic'
    if json.loads((diagnostic / 'case.json').read_text()) != asdict(deck):
        raise ValueError('Reference trace settings do not match the selected case')
    with np.load(diagnostic / 'dumps.npz', allow_pickle=False) as dumps:
        outputs = dumps['step']
        outputTimes = dumps['time']
    path = diagnostic / 'accepted.bin'
    if outputs.ndim != 1 or outputs.size < 2 or outputs.dtype.kind not in 'ui' or outputs[0] != 0 or (
            np.diff(outputs) <= 0).any():
        raise ValueError('Invalid reference output step list')
    rows = int(outputs[-1] + 1)
    count, remainder = divmod(path.stat().st_size, rows * np.dtype('<f8').itemsize)
    n, extras = divmod(count - len(CLOCKS), len(HISTORY))
    if remainder or extras or n <= 0:
        raise ValueError('Invalid accepted trace record size')
    binary = np.memmap(path, dtype='<f8', mode='r', shape=(rows, count))
    clocks = binary[:, :len(CLOCKS)]
    t = clocks[:, 0]
    if (not np.array_equal(t[outputs], outputTimes) or not np.array_equal(outputTimes, deck.times)
            or not np.array_equal(t[:-1] + clocks[:-1, 1], t[1:]) or np.any(np.diff(t[1:]) <= 0.)
            or t[0] != 0. or t[1] != 0. or not np.isfinite(clocks).all()):
        raise ValueError('Invalid reference clocks or output schedule')
    return binary, n, outputs


def referenceRow(binary, i, n, config):
    record = binary[i]
    row = {name: float(value) for name, value in zip(CLOCKS, record[:len(CLOCKS)], strict=True)}
    particles = record[len(CLOCKS):].reshape(len(HISTORY), n)
    row.update(zip(HISTORY, particles, strict=True))
    if config.imhd == 1:
        for key in ('Bx', 'By', 'Bz'):
            row[key + 'OverRho'] = row[key]
            row[key] = row[key] * row['rho']
    return row


def restoreSystem(row, i, outputs, config):
    def column(name):
        return torch.tensor(row[name], dtype=torch.float64)

    def vector(*names):
        return torch.stack([column(name) for name in names], dim=1)

    native = ('BxOverRho', 'ByOverRho', 'BzOverRho') if config.imhd == 1 else ('Bx', 'By', 'Bz')
    state = ND21State2D(vector('x', 'y'), vector('vx', 'vy', 'vz'), vector(*native), column('m'),
                        column('rho'), column('h'), column('u'), column('alpha'), column('gradh').reciprocal(),
                        column('psi'))
    rates = ND21Rates2D(vector('dvx', 'dvy', 'dvz'), vector('dbx', 'dby', 'dbz'), column('den'),
                        column('dalpha'), column('dpsi'), column('drho'), column('dh'), column('dtCourant'),
                        column('dtForce'), column('dtAV'), column('divB'),
                        vector('gradPsiX', 'gradPsiY', 'gradPsiZ'))
    index = int(np.searchsorted(outputs, i, side='right') - 1)
    return ND21System2D(state, rates, t=row['time'], dt=row['dt'], step=i, outputIndex=index,
                        outputDue=bool(outputs[index] == i))


def transitions(times, sourceSteps=()):
    final = len(times) - 1
    nearest = {min(final - 1, int(np.abs(times - target).argmin()))
               for target in TIMES if target < times[-1]}
    if any(not 0 <= i < final for i in sourceSteps):
        raise ValueError(f'Explicit source steps must be in [0, {final - 1}]')
    interior = set(sourceSteps) if sourceSteps else set(map(int, np.linspace(0, final - 1, 10, dtype=int)))
    return sorted(nearest | interior | set(range(min(4, final))) | set(range(max(0, final - 10), final)))


def summarize(group, measure):
    key = max(group, key=lambda field: group[field][measure])
    return dict(field=key, **group[key])


def compare(got, expect, config):
    lengths = dict(zip(('x', 'y'), np.subtract(config.xmax, config.xmin), strict=True))
    groups = {key: {} for key in ('state', 'rates', 'clocks')}
    for key, expected in expect.items():
        actual = got[key]
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f'Nonfinite {key} in replay')
        item = metric(actual, expected, lengths.get(key))
        if key in CLOCKS:
            group = 'clocks'
            item.update(actual=float(actual), expected=float(expected))
        else:
            group = 'state' if key in STATE or key.endswith('OverRho') else 'rates'
            i, = item.pop('worst')
            item.update(particle=i, position=[float(expect[axis][i]) for axis in ('x', 'y')],
                        actual=float(actual[i]), expected=float(expected[i]))
        groups[group][key] = item
    return groups


def replay(case, reference, sourceSteps=(), *, allSteps=False):
    start = time.perf_counter()
    deck = CASES[case]
    config = replace(nd21Config2D(deck.name), psep=deck.psep, endTime=deck.end,
                     outputInterval=deck.interval, courantFactor=deck.courant, idivbzero=deck.cleaning)
    binary, n, outputs = readTrace(reference, deck)
    rows = []
    steps = range(len(binary) - 1) if allSteps else transitions(binary[:, 0], sourceSteps)
    samples = [None, *steps]
    measures = dict(state='scaled', rates='scaled', clocks='peak')
    for i in samples:
        if i is None:
            state, _ = sampleND21(deck.name, config)
            got = initializeND21(state, config)
            j = 0
        else:
            saved = restoreSystem(referenceRow(binary, i, n, config), i, outputs, config)
            got = nd21Step(saved, config)
            j = i + 1
            if (got.step, got.outputIndex, got.outputDue, got.finished) != (
                    j, np.searchsorted(outputs, j, side='right') - 1, j in outputs, j == outputs[-1]):
                raise ValueError(f'Output metadata differs at step {j}')
        expect = referenceRow(binary, j, n, config)
        groups = compare(sample(got, config), expect, config)
        peaks = {group: summarize(fields, measures[group]) for group, fields in groups.items()}
        row = dict(sourceStep=i, sourceTime=None if i is None else saved.t, inputDt=None if i is None else saved.dt,
                   step=j, time=expect['time'], peaks=peaks, **groups)
        rows.append(row)
        summary = ' '.join(f"{group} {value['field']} {value[measures[group]]:.3g}" for group, value in peaks.items())
        print(f"replay {i} -> {j}, t={expect['time']:.9g} | {summary}", flush=True)
    peak = {}
    for group in rows[0]['peaks']:
        row = max(rows, key=lambda row: row['peaks'][group][measures[group]])
        peak[group] = dict(step=row['step'], time=row['time'], **row['peaks'][group])
    elapsed = time.perf_counter() - start
    return dict(case=case, reference=str(reference), config=asdict(config), particles=n,
                referenceSteps=len(binary) - 1, steps=len(rows) - 1, allSteps=allSteps,
                wallSeconds=elapsed, msPerReplay=1000. * elapsed / len(rows), peak=peak, replays=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='Reference root containing diagnostic/')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--sourceSteps', type=int, nargs='+', default=(),
                           help='Replace the evenly spaced interior samples with these source steps')
    selection.add_argument('--allSteps', action='store_true',
                           help='Replay every transition from a separately restored reference row')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.case, args.reference, args.sourceSteps, allSteps=args.allSteps)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f"{result['steps']} isolated transitions, {result['wallSeconds']:.3f} s, "
          f"{result['msPerReplay']:.3f} ms/replay including startup. Saved {args.output}.", flush=True)
