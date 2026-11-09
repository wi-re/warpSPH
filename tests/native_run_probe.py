"""Complete periodic native computation; optionally reject all Warp imports.

Standalone so the same maintained probe can qualify an isolated installation.
The tiny three-step validation loop intentionally omits video and streams progress.
"""
import argparse
import importlib.abc
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--result', required=True)
p.add_argument('--device', default='cpu')
p.add_argument('--scheme', default='Monaghan')
a = p.parse_args()
if os.environ.get('WARPSPHCORE_BACKEND', 'warp') == 'native':
    class NoWarp(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] == 'warp':
                raise AssertionError('Native run attempted Warp import: ' + name)
    sys.meta_path.insert(0, NoWarp())
else:
    import warp as wp
    def reject(*args, **kwargs):
        raise AssertionError('Complete native computation attempted a Warp launch')
    for name in ('launch', 'launch_tiled', 'capture_launch', 'capture_begin'):
        if hasattr(wp, name):
            setattr(wp, name, reject)
    wp.Launch.launch = reject

from warpSPHBootstrap import bootstrap
bootstrap(precision=os.environ.get('warpSPHCore_PRECISION', 'float32'))
import h5py
import torch
from warpSPH.runner import run
from warpSPH.cases.compressible.greshoVortex import greshoVortexCase

torch.manual_seed(5871)
result = run(greshoVortexCase, device=a.device, scheme=a.scheme, nx=12, nSteps=3,
    maxDt=.0001, neighborBackend='native', execution='eager', plot=False,
    video=False, store=True, storeMode='trajectory', exportInterval=1e-5,
    storeInterval=1, exportRoot=a.output, show=False, quiet=True, progress=True,
    cudaGraph=False, pipelineOutputs=False)
assert result.nSteps == 3 and not result.diverged
state = result.state.state
fields = ('positions', 'velocities', 'supports', 'masses', 'densities', 'pressures',
          'UIDs', 'kinds', 'materials')
optional = ('internalEnergies', 'entropies', 'alphas', 'alpha0s', 'Q', 'volumes')
if a.scheme == 'Monaghan':
    assert all(isinstance(getattr(state, name), torch.Tensor) for name in optional[:4])
if a.scheme in ('MFM', 'MFV'):
    assert isinstance(state.Q, torch.Tensor)
fields += tuple(name for name in optional if isinstance(getattr(state, name, None), torch.Tensor))
values = {name: getattr(state, name).detach().cpu().clone() for name in fields}
assert all(value.isfinite().all() for value in values.values())
assert (values['densities'] > 0).all() and (values['supports'] > 0).all()
with h5py.File(result.exportPath + '/trajectory.h5', 'r') as f:
    assert len(f['times']) == 3
    last = f['times'][sorted(f['times'])[-1]][()].item()
    assert last == float(result.state.t)
energy = result.series('totalEnergy')
assert abs(energy[-1] - energy[0]) <= 4e-5 * abs(energy[0])
values.update(t=float(result.state.t), totalEnergy=energy.tolist())
torch.save(values, a.result)
if os.environ.get('WARPSPHCORE_BACKEND') == 'native':
    assert not any(name.split('.')[0] == 'warp' for name in sys.modules)
print('QUALIFIED ' + json.dumps(dict(steps=result.nSteps,
    runtime=os.environ.get('WARPSPHCORE_BACKEND', 'warp'), output=result.exportPath,
    wall_seconds=result.wallTime, step_ms=result.series('stepTime_ms').tolist())), flush=True)
