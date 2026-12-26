"""Advance a CUDA SPMHD benchmark independently of all reference histories."""
import argparse
from collections import deque
from types import SimpleNamespace
import json
from pathlib import Path
import time

import numpy as np
import torch
import warp as wp
from warpSPHCore import get_torch_precision

from cuda_history import History
from seed_controls import withCourant
from decks import LINE, PLANE, VOLUME, SHOCKS, configuration, settings
from warpSPH.runner.media import encodeFrames
from warpSPH.runner.caseSpec import CaseSpec
from warpSPH.runner.runner import STALL_WINDOW_STEPS, _stallWatchdog
from warpSPH.runner.velocityAlarm import VelocityAlarm
from warpSPH.sample.spmhd import sampleSPMHD
from warpSPH.initializers.spmhd import initializeSPMHD
from warpSPH.modules.eos.idealGas import idealGasPressure
from stepper import SPMHDGraph


def build(config, *, boundedCandidates=True):
    state = sampleSPMHD(config)
    # This bounds cell width, not physical support. Any violation stops the run.
    if config.phantom:
        return initializeSPMHD(state, config, maxSupport=3.25*config.psep, neighborsPerParticle=256,
                               boundedCandidates=boundedCandidates)
    width = {'mstable': 4.5, 'morstang': 6., 'mrotor': 4., 'mblast': 6., 'msheet': 6., 'jadvect': 4.5, 'kh': 4.5,
             'mshk1': 26., 'mshk3': 5., 'mshk7': 5., 'mshk1-2d': 8.}
    # The archived unstable wave expands beyond 6.26 spacings in the
    # reference. Reserve room for rarefaction without clipping physical h.
    if config.case == 'mstable' and config.imagforce == 3 and config.equilibriumBeta is None:
        width['mstable'] = 9.
    pressure = 1. if config.case == 'mrotor' else None
    if config.case in ('mblast', 'kh', 'msheet'):
        pressure = idealGasPressure(state.densities, state.internalEnergies, config.gamma)
    return initializeSPMHD(state, config, maxSupport=width[config.case]*config.psep, initialPressure=pressure)


def save(root, history, outputs, kinds, timing):
    (root/'timing.json').write_text(json.dumps(timing, indent=2)+'\n')
    if not history:
        return
    arrays = {name: np.stack([row[name] for row in history]) for name in history[0]}
    np.savez(root/'trace.npz', **arrays)
    public = {name: values[outputs] for name, values in arrays.items()}
    public['kind'] = np.broadcast_to(kinds, public['x'].shape)
    np.savez(root/'dumps.npz', step=outputs, **public)


def run(exportRoot, case, *, cleanSigma=None, courant=None, block=16, video=True, plot=True, progress=True,
        velocityAlarmPlotInterval=1, stallProgress=1.e-3):
    if not torch.cuda.is_available() or get_torch_precision() != torch.float64:
        raise RuntimeError('The matched validation driver requires CUDA and warpSPHCore_PRECISION=float64')
    if not 1 <= block <= 128:
        raise ValueError('Validation block size must be between 1 and 128')
    config = withCourant(configuration(case, cleanSigma), courant)
    if config.phantom:
        count = round(config.endTime/config.outputInterval)
        deck = SimpleNamespace(times=np.arange(count+1)*config.outputInterval)
    else:
        deck = PLANE[case] if config.dim == 2 else SHOCKS[case]
    root = Path(exportRoot)
    root.mkdir(parents=True, exist_ok=False)
    (root/'case.json').write_text(json.dumps(settings(case, config), indent=2)+'\n')
    print(f'Initializing {case} on {torch.cuda.get_device_name()}', flush=True)
    wp.init()
    start = time.perf_counter()
    system = build(config)
    kinds = system.state.kinds.cpu().numpy()
    recorder = History(system, config, block)
    graph = SPMHDGraph(system, config)
    setup = time.perf_counter()-start
    frames = viewer = None
    label = 'Warp CUDA' if cleanSigma is None else f'Warp CUDA   /   constrained σ={cleanSigma:g}'
    if '-ar-' in case:
        from nd21_reference import resistivityLabel
        label += '   /   ' + resistivityLabel(config.alphaBMin, config.iavlimB)
    if plot:
        if config.phantom:
            from phantom_frames import WaveFrames
            frames = WaveFrames(root, case, label, cleanSigma=cleanSigma)
        elif config.dim == 2:
            from nd21_2d_reference import makeFrames
            frames = makeFrames(root, deck, label)
        else:
            from brio_wu_plot import BrioWuProfiles
            frames = BrioWuProfiles(root, {}, paper=True, tube=deck.name)
            frames.caseTitle = f'{label}   /   {deck.title}   /   N = {len(kinds)}'
    if config.dim >= 2 or '-ar-' in case:
        from nd21_2d_viewer import Viewer
        viewer = Viewer(root, config, label+' / '+case, kinds=kinds)
    # The release writes at nonuniform step numbers. Use the runner's
    # watchdogs on accepted snapshots without polling a later queued step.
    scale = .00025 if config.phantom else max(config.vxLeft, -config.vxRight, .1 if config.case == 'mstable' else 1.5)
    if case.startswith(('alfven', 'seed')):
        scale = .1
    spec = CaseSpec(caseName=case, velocityScale=scale, tLimit=config.endTime, plot=plot,
                    velocityAlarmPlotInterval=velocityAlarmPlotInterval, stallProgress=stallProgress)
    ctx = SimpleNamespace(spec=spec, config=SimpleNamespace(dt=0.), scratch={})
    watchdog = SimpleNamespace(diverged=False, stopReason=None)
    recent = deque(maxlen=STALL_WINDOW_STEPS + 1)
    alarm = VelocityAlarm(ctx, system, write=lambda msg: print(msg, flush=True))
    history, outputs, events = [], [], []
    complete = False
    start = last = time.perf_counter()
    try:
        while not complete:
            for clock, row, duration in recorder.capture(graph if history else None):
                t, dt = float(clock['time']), float(clock['dt'])
                step = int(clock['step'])
                if step != len(history):
                    raise RuntimeError(f'Unexpected device step {step} after {len(history)} samples')
                history.append(row)
                if step:
                    events.append(duration)
                if clock['outputDue']:
                    outputs.append(step)
                vmax = float(clock['maxSpeed'])
                ctx.config.dt = dt
                if alarm.check(ctx, system, vmax, step, t):
                    raise RuntimeError(alarm.stopReason)
                _stallWatchdog(ctx, watchdog, print, step, t, 0, recent)
                if watchdog.diverged:
                    raise RuntimeError(watchdog.stopReason)
                now = time.perf_counter()
                if progress and (clock['outputDue'] or step < 4 or now-last > .25):
                    print(f'step={step:5d} | t={t:.10g} | dt={dt:.6g} | maxVelocity={vmax:.6g} | '
                          f'wall={now-start:.3f}s | graph={duration:.4f} ms', flush=True)
                    last = now
                if clock['invalid']:
                    raise RuntimeError(f'stopping on device status {clock}')
                if frames and (clock['outputDue'] or
                               (alarm.level is not None and step % spec.plotInterval == 0)):
                    if config.dim >= 2:
                        frames.draw(row, step)
                    else:
                        frames.draw(row, t, step)
                if viewer:
                    viewer.step(row, step)
                if clock['finished']:
                    times = [history[i]['time'] for i in outputs]
                    atol = 2*np.spacing(max(config.endTime, 1.)) if config.phantom else 0.
                    if len(times) != len(deck.times) or not np.allclose(times, deck.times, rtol=0., atol=atol):
                        raise RuntimeError('Incomplete benchmark output schedule')
                    complete = True
                    break
    finally:
        seconds = time.perf_counter()-start
        steps = max(1, len(events))
        timing = dict(completed=complete, device=torch.cuda.get_device_name(), precision='float64',
                      steps=outputs, lastStep=len(events), setupSeconds=setup, seconds=seconds,
                      msPerStep=1.e3*seconds/steps, solverSeconds=sum(events)/1.e3,
                      solverMsPerStep=sum(events)/steps, cudaGraph=True, graphLaunches=graph.launches,
                      validationBlock=block, boundedCandidates=system.workspace.density.boundedCandidates)
        print(f'completed={complete} | steps={len(events)} | wall={seconds:.4f}s | '
              f'{timing["msPerStep"]:.4f} ms/step | CUDA events={timing["solverMsPerStep"]:.5f} ms/step',
              flush=True)
        if viewer:
            viewer.close(complete)
        if frames:
            frames.close()
        save(root, history, outputs, kinds, timing)
        if frames and video and outputs and complete and not encodeFrames(str(root), framerate=8, gif=False):
            raise RuntimeError('Could not encode CUDA benchmark video')
    return timing


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exportRoot', type=Path, required=True)
    parser.add_argument('--case', choices=[*LINE, *PLANE, *VOLUME], required=True)
    parser.add_argument('--cleanSigma', type=float)
    parser.add_argument('--courant', type=float, choices=(.3, .15), help='Seeded wave timestep control')
    parser.add_argument('--block', type=int, default=16, help='Steps between validation exports')
    args = parser.parse_args()
    run(args.exportRoot, args.case, cleanSigma=args.cleanSigma, courant=args.courant, block=args.block,
        plot=True, video=True, progress=True, velocityAlarmPlotInterval=1, stallProgress=1.e-3)
