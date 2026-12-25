"""Advance the NDSPMHD v2.1 mshk1 problem from warpSPH's own initial state."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from brio_wu_plot import BrioWuProfiles
from nd21_reference import CASES, STATE, TRACE
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.nd21 import brioWuND21
from warpSPH.schemes.experimental.nd21 import initializeND21, nd21Step
from warpSPH.systems.nd21 import ND21Config


def sample(system):
    state, rates = system.state, system.rates
    row = dict(time=float(system.t), dt=float(system.dt), dtCourant=float(rates.dtCourant),
               dtForce=float(rates.dtForce), dtAV=float(rates.dtAV))
    aliases = {'Bx': 'bx', 'By': 'by', 'u': 'en'}
    for name in TRACE:
        value = getattr(state if name in STATE else rates, aliases.get(name, name))
        row[name] = value.detach().numpy().copy()
    return row


def physical(row):
    return dict(row, p=row['rho'] * row['u'])


def writeTrace(path, history, outputs):
    fields = {key: np.stack([row[key] for row in history]) for key in history[0]}
    np.savez(path / 'trace.npz', **fields)
    if outputs:
        np.savez(path / 'dumps.npz', step=outputs, **physical({k: v[outputs] for k, v in fields.items()}))


def run(exportRoot, *, case='mshk1', plot=True, video=True, progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3):
    """Short CPU fixture. No reference profile or timestep is an input."""
    path = Path(exportRoot)
    path.mkdir(parents=True, exist_ok=False)
    history, outputs = [], []
    frames = None
    solverSeconds = 0.
    started = time.perf_counter()
    psep, courant = CASES[case]
    state, config = brioWuND21(ND21Config(psep=psep, courantFactor=courant))
    settings = dict(case=case, psep=config.psep, courant=config.courantFactor)
    (path / 'case.json').write_text(json.dumps(settings) + '\n')
    if state.x.dtype != torch.float64 or state.x.device.type != 'cpu':
        raise ValueError('The NDSPMHD comparison needs CPU double precision')
    system = initializeND21(state, config)
    setup = time.perf_counter() - started
    if plot:
        frames = BrioWuProfiles(path, {}, paper=True)
        frames.caseTitle = f'warpSPH   /   Brio–Wu   /   N = {len(state.x)}, C = {courant:g}'
    start = last = time.perf_counter()
    ok = False
    try:
        while True:
            row = sample(system)
            step = system.step
            t = row['time']
            history.append(row)
            output = step == 0 or system.outputDue
            if output:
                outputs.append(step)
            vmax = float(np.hypot(row['vx'], row['vy']).max())
            alarm = vmax > 100
            if alarm:
                print(f'[warpSPH] VELOCITY ALARM step={step} t={t:.10g} vmax={vmax:.6g}', flush=True)
            now = time.perf_counter()
            if progress and (output or step < 4 or now - last >= .2):
                print(f'step={step:4d} | t={t:.12g} | next dt={row["dt"]:.8g} | '
                      f'maxVelocity={vmax:.7g} | wall={now-start:.3f}s', flush=True)
                last = now
            if any(not np.isfinite(v).all() for v in row.values()):
                raise RuntimeError(f'non-finite state at step {step}')
            invalid = any(row[k].min() <= 0 for k in ('rho', 'h', 'm', 'u')) or np.diff(row['x']).min() <= 0
            if frames and (output or invalid or (alarm and step % velocityAlarmPlotInterval == 0)):
                frames.draw(physical(row), t, step)
            if invalid:
                raise RuntimeError(f'stopping on lost ordering or positivity at step {step}')
            if t >= .1:
                break
            if step and (step >= 10000 or row['dt'] <= 0 or
                         (row['dt'] < stallProgress * history[1]['dt'] and t + row['dt'] < .01 * len(outputs))):
                raise RuntimeError(f'stopping on stalled timestep at step {step}, t={t}')
            before = time.perf_counter()
            system = nd21Step(system, config)
            solverSeconds += time.perf_counter() - before
        if t != .1 or len(outputs) != 11 or outputs[-1] != step:
            raise RuntimeError(f'Incorrect output schedule {outputs}, t={t}')
        ok = True
    finally:
        wall = time.perf_counter() - start
        if frames:
            frames.close()
        if history:
            writeTrace(path, history, outputs)
            count = len(history) - 1
            timing = dict(completed=ok, steps=outputs, lastStep=count, setupSeconds=setup, seconds=wall,
                          msPerStep=1000 * wall / max(count, 1), solverSeconds=solverSeconds,
                          solverMsPerStep=1000 * solverSeconds / max(count, 1))
            (path / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
            print(timing, flush=True)
            if video and frames and not encodeFrames(str(path), framerate=4, gif=False):
                raise RuntimeError('Unable to encode Brio–Wu movie')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, default='mshk1')
    args = parser.parse_args()
    run(args.exportRoot, case=args.case, plot=True, video=True, progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
