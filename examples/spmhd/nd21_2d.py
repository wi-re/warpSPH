"""Run the two periodic NDSPMHD cases independently of any reference trajectory."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from nd21_2d_frames import Frames, divergence
from nd21_2d_reference import CASES
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.nd21_2d import sampleND21
from warpSPH.schemes.experimental.nd21_2d import initializeND21, nd21Step
from warpSPH.systems.nd21_2d import nd21Config2D


def sample(system, config):
    state, rates = system.state, system.rates
    row = dict(time=system.t, dt=system.dt, dtCourant=float(rates.dtCourant),
               dtForce=float(rates.dtForce), dtAV=float(rates.dtAV))
    row.update(x=state.x[:, 0], y=state.x[:, 1], m=state.m, rho=state.rho, h=state.h,
               u=state.en, alpha=state.alpha, psi=state.psi, gradh=state.gradh,
               alphaB=torch.full_like(state.alpha, config.alphaBMin),
               dalphaB=torch.zeros_like(state.alpha))
    for name in ('den', 'dalpha', 'dpsi', 'divB', 'drho', 'dh'):
        row[name] = getattr(rates, name)
    physical = state.magneticField(config)
    for i, axis in enumerate('xyz'):
        row['v'+axis] = state.v[:, i]
        row['B'+axis] = physical[:, i]
        if config.imhd == 1:
            row['B'+axis+'OverRho'] = state.b[:, i]
        row['dv'+axis] = rates.dv[:, i]
        row['db'+axis] = rates.db[:, i]
        row['gradPsi'+axis.upper()] = rates.gradPsi[:, i]
    if getattr(config, 'cleanSigma', None) is not None:
        row['phi'] = row.pop('psi')
        row['dphi'] = row.pop('dpsi')
        for k in ('dtClean', 'cleaningEnergy', 'cleaningDamping', 'cleaningDivB'):
            row[k] = getattr(rates, k)
    return {k: v.detach().numpy().copy() if torch.is_tensor(v) else v for k, v in row.items()}


def save(root, history, outputs, config, timing):
    fields = {key: np.stack([row[key] for row in history]) for key in history[0]}
    np.savez(root / 'trace.npz', **fields)
    dumps = {k: v[outputs] for k, v in fields.items()}
    dumps['p'] = (config.gamma-1.) * dumps['u'] * dumps['rho']
    np.savez(root / 'dumps.npz', step=outputs, **dumps)
    (root / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')


def run(exportRoot, *, case, cleanSigma=None, plot=True, video=True, progress=True,
        velocityAlarmPlotInterval=1, stallProgress=1.e-3):
    """Serial CPU FP64 verification fixture with accepted-state diagnostics."""
    root = Path(exportRoot)
    root.mkdir(parents=True, exist_ok=False)
    deck = CASES[case]
    config = replace(nd21Config2D(deck.name), psep=deck.psep, courantFactor=deck.courant,
                     endTime=deck.end, idivbzero=deck.cleaning)
    if cleanSigma is not None:
        config = replace(config, cleanSigma=cleanSigma)
    settings = dict(case=case, deck=asdict(deck), cleanSigma=cleanSigma, config=asdict(config))
    (root / 'case.json').write_text(json.dumps(settings, indent=2)+'\n')
    before = time.perf_counter()
    state, config = sampleND21(deck.name, config)
    system = initializeND21(state, config)
    setup = time.perf_counter() - before
    label = 'warpSPH' if cleanSigma is None else f'warpSPH   /   constrained σ={cleanSigma:g}'
    frames = Frames(root, deck, label) if plot else None
    viewer = None
    if case == 'morstang':
        from nd21_2d_viewer import Viewer
        viewer = Viewer(root, config, label + ' Orszag–Tang 128²')
    history, outputs = [], []
    solverSeconds = 0.
    ok = False
    start = last = time.perf_counter()
    try:
        while True:
            row = sample(system, config)
            history.append(row)
            t, dt, step = system.t, system.dt, system.step
            if system.outputDue:
                outputs.append(step)
            vmax = np.sqrt(sum(row[k]**2 for k in ('vx', 'vy', 'vz'))).max()
            alarm = vmax > (10. if deck.wave else 150.)
            if alarm:
                print(f'[warpSPH] VELOCITY ALARM step={step} t={t} vmax={vmax}', flush=True)
            now = time.perf_counter()
            if progress and (system.outputDue or step < 4 or now-last >= .3):
                print(f'step={step:4d} | t={t:.12g} | next dt={dt:.7g} | maxVelocity={vmax:.6g} | '
                      f'mean h|divB|/|B|={divergence(row).mean():.4g} | wall={now-start:.3f}s', flush=True)
                last = now
            if any(not np.isfinite(v).all() for v in row.values()):
                raise RuntimeError(f'non-finite state at step {step}')
            invalid = any(row[k].min() <= 0. for k in ('rho', 'h', 'm', 'u'))
            if frames and (system.outputDue or invalid or (alarm and step % velocityAlarmPlotInterval == 0)):
                frames.draw(row, step)
            if invalid:
                raise RuntimeError(f'stopping on lost positivity at step {step}')
            if viewer is not None:
                viewer.step(system)
            if system.finished:
                break
            if step and (dt <= 0. or t <= history[-2]['time'] and step > 1
                         or dt < stallProgress*history[1]['dt'] and t+dt < deck.interval*len(outputs)):
                raise RuntimeError(f'stopping on stalled timestep at step {step}, t={t}')
            before = time.perf_counter()
            system = nd21Step(system, config)
            solverSeconds += time.perf_counter() - before
        if not np.array_equal([history[i]['time'] for i in outputs], deck.times) or t != deck.end:
            raise RuntimeError('Incomplete output schedule')
        ok = True
    finally:
        wall = time.perf_counter() - start
        if viewer is not None:
            viewer.close(system, ok)
        if frames:
            frames.close()
        if history:
            steps = len(history) - 1
            timing = dict(completed=ok, steps=outputs, lastStep=steps, setupSeconds=setup, seconds=wall,
                          msPerStep=1000*wall/max(steps, 1), solverSeconds=solverSeconds,
                          solverMsPerStep=1000*solverSeconds/max(steps, 1))
            save(root, history, outputs, config, timing)
            print(timing, flush=True)
            if video and frames and not encodeFrames(str(root), framerate=8, gif=False):
                raise RuntimeError('Could not encode candidate movie')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--cleanSigma', type=float, help='Local Tricco et al. constrained cleaning control')
    parser.add_argument('--exportRoot', type=Path, required=True)
    args = parser.parse_args()
    run(args.exportRoot, case=args.case, cleanSigma=args.cleanSigma, plot=True, video=True,
        progress=True, velocityAlarmPlotInterval=1, stallProgress=1.e-3)
