"""Record a matched history using the registered Warp CUDA cases and normal runner."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from warpSPHCore import get_torch_precision

from cuda_history import History
from warpSPH.cases.magnetic.spmhd import caseForPreset
from warpSPH.configurations.spmhdPresets import LINE, PLANE, VOLUME, SHOCKS, settings
from warpSPH.runner import run as runCase
from warpSPH.runner.configuration import executionConfiguration


class ComparisonTrace:
    """Optional observer for full release diagnostics, including the startup row."""

    def __init__(self, root, preset, block):
        self.root, self.preset, self.block = root, preset, block
        self.rows, self.outputs = [], []
        self.history = None

    def attach(self, case):
        def initial(ctx, system):
            metadata = case.extraData(ctx, system) if case.extraData else {}
            if self.history is not None:
                return metadata
            config = ctx.schemeConfig
            record = settings(self.preset, config)
            (self.root/'case.json').write_text(json.dumps(record, indent=2)+'\n')
            self.kinds = system.state.kinds.cpu().numpy()
            self.history = History(system, config, self.block)
            self.consume(self.history.append())
            self.started = time.perf_counter()
            return metadata

        def accepted(ctx, system, step):
            if case.acceptedStep:
                case.acceptedStep(ctx, system, step)
            self.consume(self.history.append())

        return replace(case, extraData=initial, acceptedStep=accepted)

    def consume(self, batch):
        for clock, row in batch:
            step = int(clock['step'])
            if step != len(self.rows) or clock['invalid']:
                raise RuntimeError(f'Invalid accepted history after {len(self.rows)} rows: {clock}')
            if clock['outputDue']:
                self.outputs.append(step)
            self.rows.append(row)

    def verify(self, result):
        if result.diverged or result.stopReason:
            raise RuntimeError(result.stopReason or 'SPMHD trajectory diverged')
        config = result.ctx.schemeConfig
        if config.phantom:
            count = round(config.endTime/config.outputInterval)
            expected = np.arange(count+1)*config.outputInterval
        else:
            expected = (PLANE if config.dim == 2 else SHOCKS)[self.preset].times
        times = [self.rows[i]['time'] for i in self.outputs]
        atol = 2*np.spacing(max(config.endTime, 1.)) if config.phantom else 0.
        if (len(self.rows) != result.nSteps+1 or self.outputs[-1:] != [result.nSteps]
                or len(times) != len(expected) or not np.allclose(times, expected, rtol=0., atol=atol)):
            raise RuntimeError('Incomplete benchmark output schedule')

    def save(self):
        if not self.rows:
            return
        arrays = {name: np.stack([row[name] for row in self.rows]) for name in self.rows[0]}
        np.savez(self.root/'trace.npz', **arrays)
        public = {name: values[self.outputs] for name, values in arrays.items()}
        public['kind'] = np.broadcast_to(self.kinds, public['x'].shape)
        np.savez(self.root/'dumps.npz', step=self.outputs, **public)


def run(exportRoot, case, *, cleanSigma=None, courant=None, block=16, video=True, plot=True, progress=True,
        velocityAlarmPlotInterval=1, stallProgress=1.e-3):
    if not torch.cuda.is_available() or get_torch_precision() != torch.float64:
        raise RuntimeError('The matched validation driver requires CUDA and warpSPHCore_PRECISION=float64')
    if not 1 <= block <= 128:
        raise ValueError('Validation block size must be between 1 and 128')
    root = Path(exportRoot)
    root.mkdir(parents=True, exist_ok=False)
    trace = ComparisonTrace(root, case, block)
    observed = trace.attach(caseForPreset(case))
    params = dict(preset=case, cleanSigma=cleanSigma, courant=courant)

    def launch(watched):
        return runCase(watched, params=params, exportRoot=str(root), plot=plot, video=video,
                       plotBackend='vispy', show=False, progress=progress, quiet=True, cudaGraph=True,
                       velocityAlarmPlotInterval=velocityAlarmPlotInterval, stallProgress=stallProgress)

    # Checkout-only adapter shared by the validation scripts.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from scripts._runWatch import runWithViewer
    finally:
        sys.path.pop(0)
    start = time.perf_counter()
    timing = dict(completed=False, device=torch.cuda.get_device_name(), precision='float64',
                  validationBlock=block, runnerCase=observed.name)
    try:
        result = runWithViewer(observed, launch, root, name=f'SPMHD / {case}')
        trace.consume(trace.history.flush())
        trace.verify(result)
        if plot and result.ctx.scratch.get('plotBackend') != 'vispy':
            raise RuntimeError('Matched video requires the VisPy backend')
        graph = executionConfiguration(result.ctx)['wholeStep']
        if graph['acceptedReplays'] != result.nSteps:
            raise RuntimeError(f'Incomplete CUDA graph replay: {graph}')
        if plot and video:
            if not result.videoPath:
                raise RuntimeError('Missing runner video')
            shutil.copyfile(result.videoPath, root/'output.mp4')
        solver = sum(result.series('stepTime_ms'))
        timing.update(completed=True, setupSeconds=trace.started-start, cudaGraph=True,
                      graphLaunches=graph['replayLaunches'], graph=graph,
                      boundedCandidates=result.state.workspace.density.boundedCandidates,
                      solverSeconds=solver/1.e3, solverMsPerStep=solver/result.nSteps)
    finally:
        if trace.history is not None:
            trace.consume(trace.history.flush())
        steps = max(0, len(trace.rows)-1)
        seconds = time.perf_counter()-start
        timing.update(steps=trace.outputs, lastStep=steps, seconds=seconds,
                      msPerStep=1.e3*seconds/max(1, steps))
        (root/'timing.json').write_text(json.dumps(timing, indent=2)+'\n')
        print(f'completed={timing["completed"]} | steps={steps} | wall={seconds:.4f}s | '
              f'{timing["msPerStep"]:.4f} ms/step', flush=True)
        trace.save()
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
