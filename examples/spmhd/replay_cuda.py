"""Replay each CUDA step from its own saved Fortran input."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from warpSPHCore import get_torch_precision

from cuda_history import History, fields
from decks import configuration, settings
from nd21_2d_reference import CASES, CLOCKS, VORTEX, deckMetadata, traceColumns
from nd21_reference import RYU, SHOCK_RESISTIVITY, columns as shockColumns, inputs, resistivityLabel
from warpSPH.initializers.spmhd import buildSPMHD as build
from signed_replay import SignedReplay
from validate_nd21_2d import STATE, metric
from stepper import SPMHDGraph


MEASURES = dict(state='scaled', rates='scaled', clocks='peak')


def replayColumns(deck):
    return shockColumns(deck) if deck == RYU else traceColumns(deck)


def openReference(root, deck=VORTEX, *, case=None):
    diagnostic = root / 'diagnostic'
    if deck == RYU:
        path = diagnostic/deck.path
        if (case not in SHOCK_RESISTIVITY
                or (diagnostic/'mshk3.in').read_text() != inputs((path/'mshk3.in').read_text(), case)
                or (diagnostic/'mshk3.shk').read_bytes() != (path/'mshk3.shk').read_bytes()):
            raise ValueError('Expected the specified Ryu–Jones control')
    else:
        metadata = json.loads((diagnostic / 'case.json').read_text())
        if metadata.pop('gamma', deck.gamma) != deck.gamma or metadata != deckMetadata(deck):
            raise ValueError(f'Expected the {deck.key} release')
    with np.load(diagnostic / 'dumps.npz', allow_pickle=False) as dumps:
        outputs, outputTimes = dumps['step'], dumps['time']
        n = dumps['x'].shape[1]
    if (outputs.shape != deck.times.shape or outputs.dtype.kind not in 'iu'
            or outputs[0] != 0 or np.any(np.diff(outputs) <= 0)):
        raise ValueError('Invalid reference output indices')
    path = diagnostic / 'accepted.bin'
    count, width = int(outputs[-1]) + 1, len(CLOCKS) + len(replayColumns(deck)) * n
    if path.stat().st_size != 8 * count * width:
        raise ValueError('Unexpected reference trace size')
    raw = np.memmap(path, dtype='<f8', mode='r', shape=(count, width))
    clocks = raw[:, :len(CLOCKS)]
    t, dt = clocks[:, 0], clocks[:, 1]
    if (t[0] != 0. or t[1] != 0. or dt[0] != 0. or np.any(np.diff(t[1:]) <= 0.)
            or not np.isfinite(clocks).all() or not np.array_equal(t[:-1] + dt[:-1], t[1:])
            or not np.array_equal(t[outputs], outputTimes) or not np.array_equal(outputTimes, deck.times)):
        raise ValueError('Invalid reference clocks or output schedule')
    return raw, outputs, n


def referenceRow(record, n, deck=VORTEX):
    columns = replayColumns(deck)
    row = dict(zip(CLOCKS, record[:len(CLOCKS)], strict=True))
    row.update(zip(columns, record[len(CLOCKS):].reshape(len(columns), n), strict=True))
    if deck != RYU and deck.evolvesRatio:
        for key in ('Bx', 'By', 'Bz'):
            row[key+'OverRho'] = row[key]
            row[key] = row[key]*row['rho']
    return row


class Restore:
    """Refill stable graph inputs with one pinned copy and one clock update."""

    def __init__(self, system, config, *, columns=None):
        self.system = system
        self.size = len(system.state.positions)
        views = fields(system, config)
        self.radius = config.radius
        if columns is None:
            columns = traceColumns(CASES[config.case])
        self.gradh = columns.index('gradh')
        self.h = columns.index('h')
        block = (len(columns) + 1) * self.size
        self.host = torch.empty(block + 3, dtype=torch.float64, pin_memory=True)
        self.numpy = self.host.numpy()
        self.device = torch.empty_like(self.host, device=system.t.device)
        self.destinations = [views['omega' if name == 'gradh' else name] for name in columns]
        self.destinations += [system.state.supports, system.t, system.dt, system.lastDt]
        self.sources = list(self.device[:block].view(-1, self.size).unbind(0))
        self.sources += list(self.device[block:].view(-1, 1).unbind(0))

    def row(self, record, i, previousDt, outputIndex, outputDue):
        self.restore(record[len(CLOCKS):], record[0], record[1], i, previousDt, outputIndex, outputDue)

    def restore(self, values, t, dt, i, previousDt, outputIndex, outputDue):
        block = self.numpy[:-3].reshape(-1, self.size)
        np.copyto(block[:-1].reshape(-1), values)
        np.reciprocal(block[self.gradh], out=block[self.gradh])
        np.multiply(block[self.h], self.radius, out=block[-1])
        self.numpy[-3:] = t, dt, previousDt
        self.device.copy_(self.host, non_blocking=True)
        torch._foreach_copy_(self.destinations, self.sources)
        system = self.system
        system.step.fill_(i)
        system.outputIndex.fill_(outputIndex)
        system.outputDue.fill_(int(outputDue))
        system.finished.zero_()
        system.running.fill_(1)


def compare(actual, expected, config):
    lengths = dict(zip('xy'[:config.dim], np.subtract(config.xmax, config.xmin), strict=True))
    groups = {key: {} for key in MEASURES}
    for key, want in expected.items():
        got = actual[key]
        if not np.isfinite(got).all() or not np.isfinite(want).all():
            raise ValueError(f'Nonfinite replay field {key}')
        error = metric(got, want, lengths.get(key) if key != 'x' or config.periodic[0] else None)
        if key in CLOCKS:
            group = 'clocks'
            error.update(actual=float(got), expected=float(want))
        else:
            group = 'state' if key in STATE or key == 'alphaU' or key.endswith('OverRho') else 'rates'
            i, = error.pop('worst')
            error.update(particle=i, position=[float(expected[axis][i]) for axis in lengths],
                         actual=float(got[i]), expected=float(want[i]))
        groups[group][key] = error
    return groups


def peaks(groups):
    answer = {}
    for group, columns in groups.items():
        measure = MEASURES[group]
        name = max(columns, key=lambda key: columns[key][measure])
        answer[group] = dict(field=name, **columns[name])
    return answer


def replay(reference, output, *, signedOutput=None, case='morstang', exportRoot=None):
    if signedOutput is not None and signedOutput.resolve() == output.resolve():
        raise ValueError('Signed and existing replay reports require distinct paths')
    if not torch.cuda.is_available() or get_torch_precision() != torch.float64:
        raise RuntimeError('The replay requires CUDA and warpSPHCore_PRECISION=float64')
    deck = RYU if case in SHOCK_RESISTIVITY else CASES[case]
    if signedOutput is not None and deck != VORTEX:
        raise ValueError('Signed replay is specific to the nominal vortex')
    raw, outputs, n = openReference(reference, deck, case=case)
    config = configuration(case)
    startup = time.perf_counter()
    system = build(config)
    if len(system.state.positions) != n:
        raise ValueError('Reference and independent sampler particle counts differ')
    recorder = History(system, config, block=1)
    graph = SPMHDGraph(system, config)
    restore = Restore(system, config, columns=replayColumns(deck))
    indices = np.searchsorted(outputs, np.arange(len(raw)), side='right') - 1
    setupSeconds = time.perf_counter() - startup
    records = []
    periods = dict(zip('xy'[:config.dim], np.subtract(config.xmax, config.xmin), strict=True))
    signed = SignedReplay(periods) if signedOutput is not None else None
    frames = None
    if exportRoot is not None:
        from nd21_2d_reference import makeFrames
        exportRoot.mkdir(parents=True, exist_ok=False)
        label = 'CUDA replay'
        if '-ar-' in case:
            label += '   /   ' + resistivityLabel(config.alphaBMin, config.iavlimB)
        if deck == RYU:
            from brio_wu_plot import BrioWuProfiles
            frames = BrioWuProfiles(exportRoot, {}, paper=True, tube=deck.name)
            frames.caseTitle = f'{label}   /   {deck.title}'
        else:
            frames = makeFrames(exportRoot, deck, label)
    start = time.perf_counter()
    failure = None
    try:
        for j in range(len(raw)):
            i = j - 1
            if i >= 0:
                index = int(indices[i])
                restore.row(raw[i], i, raw[i-1, 1] if i else 0., index, outputs[index] == i)
            # This synchronous export also completes the previous pinned
            # source transfer before the buffer is reused for the next row.
            clock, actual, elapsed = next(recorder.capture(graph if i >= 0 else None))
            expected = referenceRow(raw[j], n, deck)
            expectedIndex = int(indices[j])
            metadata = (j, expectedIndex, int(outputs[expectedIndex] == j), int(j == outputs[-1]))
            got = tuple(clock[k] for k in ('step', 'outputIndex', 'outputDue', 'finished'))
            if clock['invalid'] or got != metadata or clock['running'] != int(j != outputs[-1]):
                raise RuntimeError(f'Invalid replay clock at step {j}: {clock}')
            if frames and clock['outputDue']:
                if deck == RYU:
                    frames.draw(actual, actual['time'], j)
                else:
                    frames.draw(actual, j)
            groups = compare(actual, expected, config)
            if signed is not None:
                signed.add(j, actual, expected)
            maxima = peaks(groups)
            records.append(dict(sourceStep=i if i >= 0 else None, step=j, time=float(expected['time']),
                                sourceTime=float(raw[i, 0]) if i >= 0 else None,
                                inputDt=float(raw[i, 1]) if i >= 0 else None,
                                graphMilliseconds=float(elapsed), peaks=maxima, **groups))
            summary = ' '.join(f"{group} {m['field']} {m[MEASURES[group]]:.3g}" for group, m in maxima.items())
            sourceStep = i if i >= 0 else 'startup'
            print(f"replay {sourceStep} -> {j}, t={expected['time']:.10g} | {summary} | CUDA {elapsed:.4f} ms",
                  flush=True)
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        failure = str(error) or type(error).__name__
        raise
    finally:
        wallSeconds = time.perf_counter() - start
        if frames:
            frames.close()
        maximum = {}
        for group, measure in MEASURES.items():
            if records:
                row = max(records, key=lambda row: row['peaks'][group][measure])
                maximum[group] = dict(step=row['step'], time=row['time'], **row['peaks'][group])
        steps = max(0, len(records) - 1)
        result = dict(case=case, reference=str(reference), config=settings(case, config)['config'], particles=n,
                      referenceSteps=len(raw)-1, steps=steps, graphLaunches=graph.launches,
                      completed=failure is None and steps == len(raw)-1, failure=failure,
                      device=torch.cuda.get_device_name(), setupSeconds=setupSeconds, wallSeconds=wallSeconds,
                      msPerReplay=1000. * wallSeconds / max(1, steps),
                      graphMsPerReplay=sum(r['graphMilliseconds'] for r in records) / max(1, steps),
                      peak=maximum, replays=records)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        if signed is not None:
            signedReport = {key: result[key] for key in ('case', 'reference', 'particles', 'referenceSteps',
                                                         'completed', 'failure')}
            signedReport.update(signed.summary())
            signedOutput.write_text(json.dumps(signedReport, indent=2, allow_nan=False) + '\n')
    if frames:
        from warpSPH.runner.media import encodeFrames
        if not encodeFrames(str(exportRoot), framerate=8, gif=False):
            raise RuntimeError('Could not encode replay frames')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=[*CASES, *SHOCK_RESISTIVITY], default='morstang')
    parser.add_argument('--reference', type=Path, required=True, help='Reference root containing diagnostic/')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exportRoot', type=Path, help='VisPy video of restored transitions at public outputs')
    parser.add_argument('--signed-output', type=Path, help='Optional signed-error summary by replay phase')
    args = parser.parse_args()
    summary = replay(args.reference, args.output, signedOutput=args.signed_output, case=args.case, exportRoot=args.exportRoot)
    print(f"{summary['steps']} isolated CUDA replays | {summary['wallSeconds']:.3f} s | "
          f"{summary['msPerReplay']:.3f} ms/replay | {summary['graphMsPerReplay']:.3f} graph ms/replay | "
          f"saved {args.output}", flush=True)
