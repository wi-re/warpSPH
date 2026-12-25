"""Advance a CUDA SPMHD benchmark independently of all reference histories."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import warp as wp
from warpSPHCore import get_torch_precision

from cuda_history import History
from decks import LINE, PLANE, SHOCKS, configuration, settings
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.spmhd import sampleSPMHD
from warpSPH.schemes.experimental.spmhd import initializeSPMHD
from warpSPH.schemes.experimental.spmhdGraph import SPMHDGraph


def build(config):
    state = sampleSPMHD(config)
    # This bounds cell width, not physical support. Any violation stops the run.
    width = {'mstable': 4.5, 'morstang': 6., 'mshk1': 26., 'mshk3': 5., 'mshk7': 5.}
    return initializeSPMHD(state, config, maxSupport=width[config.case]*config.psep)


def save(root, history, outputs, kinds, timing):
    (root/'timing.json').write_text(json.dumps(timing, indent=2)+'\n')
    if not history:
        return
    arrays = {name: np.stack([row[name] for row in history]) for name in history[0]}
    np.savez(root/'trace.npz', **arrays)
    public = {name: values[outputs] for name, values in arrays.items()}
    public['kind'] = np.broadcast_to(kinds, public['x'].shape)
    np.savez(root/'dumps.npz', step=outputs, **public)


def run(exportRoot, case, *, cleanSigma=None, block=16, video=True, plot=True, progress=True,
        velocityAlarmPlotInterval=1, stallProgress=1.e-3):
    if not torch.cuda.is_available() or get_torch_precision() != torch.float64:
        raise RuntimeError('The matched validation driver requires CUDA and warpSPHCore_PRECISION=float64')
    if not 1 <= block <= 128:
        raise ValueError('Validation block size must be between 1 and 128')
    config = configuration(case, cleanSigma)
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
    if plot:
        if config.dim == 2:
            from nd21_2d_frames import Frames
            frames = Frames(root, deck, label)
        else:
            from brio_wu_plot import BrioWuProfiles
            frames = BrioWuProfiles(root, {}, paper=True, tube=deck.name)
            frames.caseTitle = f'{label}   /   {deck.title}   /   N = {len(kinds)}'
    if case == 'morstang':
        from nd21_2d_viewer import Viewer
        viewer = Viewer(root, config, label+' Orszag–Tang 128²')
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
                alarm = vmax > 100.*max(config.vxLeft, -config.vxRight, .1 if config.case=='mstable' else 1.5)
                if alarm:
                    print(f'[warpSPH] VELOCITY ALARM step={step} t={t} vmax={vmax}', flush=True)
                now = time.perf_counter()
                if progress and (clock['outputDue'] or step < 4 or now-last > .25):
                    print(f'step={step:5d} | t={t:.10g} | dt={dt:.6g} | maxVelocity={vmax:.6g} | '
                          f'wall={now-start:.3f}s | graph={duration:.4f} ms', flush=True)
                    last = now
                if clock['invalid']:
                    raise RuntimeError(f'stopping on device status {clock}')
                if step > 1 and (t <= history[-2]['time'] or
                        dt < stallProgress*history[1]['dt'] and t+dt < config.outputInterval*len(outputs)):
                    raise RuntimeError(f'stopping on stalled timestep at step {step}, t={t}')
                if frames and (clock['outputDue'] or alarm and step % velocityAlarmPlotInterval == 0):
                    if config.dim == 2:
                        frames.draw(row, step)
                    else:
                        frames.draw(row, t, step)
                if viewer:
                    viewer.step(row, step)
                if clock['finished']:
                    if not np.array_equal([history[i]['time'] for i in outputs], deck.times):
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
                      validationBlock=block)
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
    parser.add_argument('--case', choices=[*LINE, *PLANE], required=True)
    parser.add_argument('--cleanSigma', type=float)
    parser.add_argument('--block', type=int, default=16, help='Steps between validation exports')
    args = parser.parse_args()
    run(args.exportRoot, args.case, cleanSigma=args.cleanSigma, block=args.block,
        plot=True, video=True, progress=True, velocityAlarmPlotInterval=1, stallProgress=1.e-3)
