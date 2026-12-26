"""One-step CUDA checks from saved Phantom inputs, independent of cumulative drift."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from warpSPHCore import get_torch_precision

from cuda_history import History
from decks import VOLUME, configuration
from seed_controls import withCourant
from phantom_frames import WaveFrames
from replay_cuda import Restore
from warpSPH.initializers.spmhd import buildSPMHD as build
from stepper import SPMHDGraph
from validate_phantom import (
    CLOCK_LIMIT, FIELD_LIMIT, SEED_LIMIT, FIELDS, FORCE_DIVERGENCE, POSITIONS, _metric, _readReference,
)
from warpSPH.runner.media import encodeFrames


def replay(case, reference, stock, root, *, cleanSigma=None, courant=None):
    if not torch.cuda.is_available() or get_torch_precision() != torch.float64:
        raise RuntimeError('The Phantom comparison requires CUDA FP64')
    config = withCourant(configuration(case, cleanSigma), courant)
    ref, _, outputs, _, verified, _ = _readReference(reference, config, stock)
    if not verified:
        raise ValueError('The instrumented and pristine public outputs must agree')
    root.mkdir(parents=True, exist_ok=False)
    system = build(config)
    if ref['x'].shape[1] != len(system.state.positions):
        raise ValueError('Particle counts differ')
    recorder = History(system, config, block=1)
    graph = SPMHDGraph(system, config)
    # fields() exposes the stored field, which is B/rho in this prescription.
    keys = ('x', 'y', 'z', 'vx', 'vy', 'vz', 'rho', 'h', 'u', 'alpha', 'alphaTarget', 'gradh',
            'Bx', 'By', 'Bz', 'phi', 'dvx', 'dvy', 'dvz', 'den', 'dbx', 'dby', 'dbz', 'dphi', 'dh')
    restore = Restore(system, config, columns=keys)
    inputs = dict(ref, dh=(ref['h']/3.)*ref['divV'])
    for key in ('Bx', 'By', 'Bz'):
        inputs[key] = ref[key+'OverRho']
    lengths = dict(zip(POSITIONS, np.subtract(config.xmax, config.xmin), strict=True))
    indices = np.searchsorted(outputs, np.arange(len(ref['time'])), side='right')-1
    frames = WaveFrames(root, case, 'CUDA   /   restored Phantom input', cleanSigma=cleanSigma)
    errors, timings, failed = {}, [], []
    start = last = time.perf_counter()
    try:
        for j in range(1, len(indices)):
            i = j-1
            # The next capture completes the input copy before reusing its pinned buffer.
            values = np.concatenate([inputs[key][i] for key in keys])
            restore.restore(values, ref['time'][i], ref['dt'][i], i,
                            ref['dt'][i-1] if i else 0., int(indices[i]), i == outputs[indices[i]])
            clock, actual, elapsed = next(recorder.capture(graph))
            timings.append(elapsed)
            if (clock['invalid'] or clock['step'] != j or clock['outputIndex'] != indices[j]
                    or clock['outputDue'] != (outputs[indices[j]] == j)
                    or clock['finished'] != (j == len(indices)-1)):
                raise RuntimeError(f'Invalid restored transition {j}: {clock}')
            actual['cleaningDivergence'] = actual['cleaningDivB']
            mismatches = []
            for key in (*FIELDS, *FORCE_DIVERGENCE, 'time', 'dt'):
                delta = _metric(np.asarray(actual[key])[None], ref[key][j:j+1], lengths.get(key), offset=j)
                if key not in errors or delta['peak'] > errors[key]['peak']:
                    errors[key] = delta
                if key in ('time', 'dt'):
                    outside = delta['peak'] >= CLOCK_LIMIT and (key != 'dt' or j < len(indices)-1)
                elif config.phantomSeed and key in ('Bx', 'phi'):
                    outside = delta['peak'] >= SEED_LIMIT
                else:
                    outside = delta['scaled'] >= FIELD_LIMIT
                if outside or not np.isfinite(delta['peak']):
                    mismatches.append(key)
            if mismatches:
                failed.append(dict(step=j, fields=mismatches))
            now = time.perf_counter()
            if j < 3 or clock['outputDue'] or now-last > .4:
                print(f"step={j} | t={actual['time']:.10g} | dt={actual['dt']:.7g} | "
                      f"maxVelocity={clock['maxSpeed']:.7g} | failures={len(failed)}", flush=True)
                last = now
            if clock['outputDue']:
                frames.draw(actual, j)
    finally:
        frames.close()
    seconds = time.perf_counter()-start
    timing = dict(seconds=seconds, msPerStep=1000.*seconds/len(timings), solverMsPerStep=float(np.mean(timings)))
    result = dict(case=case, steps=len(timings), failures=failed, worst=errors, timing=timing)
    (root/'replay.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(f'{len(timings)} restored steps, {len(failed)} failures, {timing}', flush=True)
    if not encodeFrames(str(root), framerate=4, gif=False):
        raise RuntimeError('Replay video encoding failed')
    return int(bool(failed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=VOLUME, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--stock', type=Path, required=True)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--cleanSigma', type=float)
    parser.add_argument('--courant', type=float, choices=(.3, .15))
    args = parser.parse_args()
    raise SystemExit(replay(args.case, args.reference, args.stock, args.exportRoot,
                            cleanSigma=args.cleanSigma, courant=args.courant))
