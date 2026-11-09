"""Complete native runs: setup, diagnostics, output, rebuild and checkpoints.

These tiny numerical loops intentionally omit video. Every run streams progress;
Warp imports and no-Warp installation are separate qualification gates.
"""
from collections import Counter
from dataclasses import replace
import json
import os
import h5py
import pytest
import torch
from warpSPHCore._backend import BACKEND
if BACKEND == "warp":
    import warp as wp
else:
    wp = None
from warpSPH.runner import RunConfiguration, run
from warpSPH.native import backend
from warpSPHCore._backend import OPERATORS

pytestmark = pytest.mark.skipif(OPERATORS != 'native' or backend() != 'native',
                              reason='explicit native frontend/core required')
DEVICE = os.environ.get('WARPSPH_TEST_DEVICE', 'cpu')


class _KnownCheckpointHistoryMismatch(AssertionError):
    pass


# Exact committed-baseline negative control; all other fields retain their tolerances.
_INHERITED_MONAGHAN_CUDA_FP32_RESTART = {
    "alpha0s": {
        "indices": [
            [
                141
            ]
        ],
        "actual": [
            0.0
        ],
        "expected": [
            0.0009118517627939582
        ]
    },
    "alphas": {
        "indices": [
            [
                141
            ]
        ],
        "actual": [
            0.0
        ],
        "expected": [
            0.0009118517627939582
        ]
    },
    "entropyRates": {
        "indices": [
            [
                5
            ],
            [
                29
            ],
            [
                30
            ],
            [
                31
            ],
            [
                113
            ],
            [
                130
            ],
            [
                141
            ]
        ],
        "actual": [
            4.438527685124427e-05,
            0.0004921333165839314,
            0.000581601110752672,
            0.0004900063504464924,
            0.0006263395771384239,
            4.4385160435922444e-05,
            4.43851386080496e-05
        ],
        "expected": [
            0.0,
            0.0004473939479794353,
            0.0006263395771384239,
            0.0005345524405129254,
            0.0007158166845329106,
            0.0,
            0.00013315537944436073
        ]
    }
}


def reject_warp(monkeypatch):
    if wp is None:
        import sys
        assert not any(name.split('.')[0] == 'warp' for name in sys.modules)
        return
    def reject(*a, **k):
        kernel = a[0] if a else k.get('kernel')
        pytest.fail('complete native run attempted Warp execution: ' + str(getattr(kernel, 'key', kernel)))
    for name in ('launch', 'launch_tiled', 'capture_launch', 'capture_begin'):
        if hasattr(wp, name):
            monkeypatch.setattr(wp, name, reject)
    monkeypatch.setattr(wp.Launch, 'launch', reject)


@pytest.fixture
def guarded(monkeypatch):
    reject_warp(monkeypatch)
    from warpSPHCore.native._row_dispatch import Kernel
    original = Kernel.launch_native
    calls = Counter()
    def observe(self, *a, **k):
        calls[self.key] += 1
        return original(self, *a, **k)
    monkeypatch.setattr(Kernel, 'launch_native', observe)
    from warpSPH.native import _build as frontend_build
    from warpSPHCore.native import _build as core_build
    for module, label in ((frontend_build, 'frontend'), (core_build, 'core')):
        extension = module.build()
        class Observed:
            def __init__(self, extension, label):
                self.extension, self.label = extension, label
            def __getattr__(self, name):
                operation = getattr(self.extension, name)
                def launch(*a, **k):
                    calls[self.label + '.' + name] += 1
                    return operation(*a, **k)
                return launch
        observed = Observed(extension, label)
        monkeypatch.setattr(module, 'build', lambda observed=observed: observed)
    from warpSPHBoundaries.native import _build as boundary_build
    import warpSPHBoundaries.native.edge as boundary_edge
    import warpSPHBoundaries.native.fixed as boundary_fixed
    import warpSPHBoundaries.native.wall as boundary_wall
    import warpSPHBoundaries.native.contact as boundary_contact
    original_boundary_build=boundary_build.build
    def observed_boundary_build(family='edge'):
        return Observed(original_boundary_build(family),'boundaries')
    monkeypatch.setattr(boundary_build,'build',observed_boundary_build)
    for owner in (boundary_edge,boundary_fixed,boundary_wall,boundary_contact):
        monkeypatch.setattr(owner,'build',observed_boundary_build)
    from warpSPHBoundaries.scene import scene as boundary_scene
    def reject_box_table(*a,**kw):
        pytest.fail('complete native provider run attempted a legacy box-table path')
    monkeypatch.setattr(boundary_scene,'boxTables',reject_box_table)
    return calls


def check(result, calls):
    print(json.dumps(dict(scheme=result.ctx.scheme.name, device=DEVICE,
        dtype=str(result.state.state.positions.dtype), wall_seconds=result.wallTime,
        step_ms=result.series('stepTime_ms').tolist(), native_rows=dict(calls)), sort_keys=True), flush=True)
    assert result.nSteps == 3 and not result.diverged
    assert calls
    if result.state.adjacency is not None:
        assert result.state.adjacency.searchBackend == 'native'
    else:
        assert calls['core.radius'] > 0
    for field in ('positions', 'velocities', 'densities', 'pressures', 'supports'):
        assert getattr(result.state.state, field).isfinite().all(), field
    fluid = result.state.state.kinds == 0
    assert fluid.any() and (result.state.state.densities[fluid] > 0).all()
    assert float(result.state.t) > 0
    # Inspect serialized output, including the final step, rather than merely
    # checking that the runner assigned an export path.
    with h5py.File(result.exportPath + '/trajectory.h5', 'r') as f:
        assert len(f['times']) == 3
        last = f['times'][sorted(f['times'])[-1]][()].item()
        assert last == float(result.state.t)


@pytest.mark.parametrize('scheme', ['Monaghan', 'CRKSPH', 'CompSPH', 'GSPH', 'InutsukaGSPH', 'PESPH', 'MFM', 'MFV'])
def test_compressible_complete_run(tmp_path, guarded, scheme):
    result = RunConfiguration('gresho', simulation=dict(device=DEVICE,nx=12,nSteps=3,
        maxDt=.0001,neighborBackend='native',execution='eager',plot=False,video=False,
        store=True,storeMode='trajectory',exportInterval=1e-5,storeInterval=1,exportRoot=str(tmp_path),show=False,quiet=True,progress=True),
        solver=dict(scheme=scheme)).run()
    check(result, guarded)
    energy = result.series('totalEnergy')
    assert abs(energy[-1] - energy[0]) <= 4e-5 * abs(energy[0])


@pytest.mark.parametrize('scheme', ['deltaSPH', 'iisph', 'dfsph', 'dfsphPredictor', 'dfsphShift'])
@pytest.mark.parametrize('representation', ['particles', 'analytic'])
def test_sampled_wall_complete_run(tmp_path, guarded, monkeypatch, scheme, representation):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    if representation == 'analytic':monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    result = run(dambreakCase,device=DEVICE,scheme=scheme,nx=8,nSteps=3,
        maxDt=.0001,tLimit=.002,neighborBackend='native',execution='eager',
        plot=False,video=False,store=True,storeMode='trajectory',exportInterval=1e-5,storeInterval=1,exportRoot=str(tmp_path),
        show=False,quiet=True,progress=True,cudaGraph=False,pipelineOutputs=False,
        params=dict(wallRepresentation=representation))
    check(result, guarded)
    if representation == 'analytic':assert any(key.startswith('boundaries.') for key in guarded)


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('scheme', ['MFM', 'MFV'])
@pytest.mark.parametrize('closure', ['none', 'project'])
def test_meshless_complete_chunk_restart(tmp_path, guarded, monkeypatch, scheme, closure, dimension):
    import test_chunkedMeshless as fixtures
    from warpSPH.io.chunkCheckpoint import writeChunkedCheckpoint
    original = fixtures.buildChunkedVerletList
    def native_search(*args, **kwargs):
        return original(*args, **(kwargs | dict(backend='native')))
    monkeypatch.setattr(fixtures, 'buildChunkedVerletList', native_search)
    def configuration(steps=4, resume=None):
        cfg = fixtures.configuration(scheme, closure, steps=steps, resume=resume, dim=dimension)
        cfg.simulation.update(neighborBackend='native', progress=True)
        return cfg
    full = configuration().run(fixtures.chunkedCase())
    first = configuration(steps=2).run(fixtures.chunkedCase())
    path = writeChunkedCheckpoint(tmp_path/'meshless.h5', first.ctx, first.state)
    resumed = configuration(steps=2, resume=path).run(fixtures.chunkedCase(rows=1))
    assert not full.diverged and not resumed.diverged
    assert resumed.ctx.scratch['completedSteps'] == 4
    assert float(full.state.t) == float(resumed.state.t)
    assert calls_native_search(guarded)
    for name, value in vars(full.state.state).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(getattr(resumed.state.state, name), value, rtol=0, atol=0, msg=name)
    assert abs(resumed.trajectory[-1]['relativeEnergyBudgetResidual']) < 5e-6
    for result in (full, first, resumed):
        print(json.dumps(dict(scheme=scheme, closure=closure, wall_seconds=result.wallTime,
            step_ms=result.series('stepTime_ms').tolist())), flush=True)


def calls_native_search(calls):
    return any('radius' in key or 'chunk' in key or 'search_index' in key for key in calls)


def test_complete_graph_recaptures_after_rebuild(guarded, monkeypatch):
    if not DEVICE.startswith('cuda'):
        pytest.skip('CUDA graph requires CUDA selection')
    from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase
    eager_case = tgvWeaklyCompressibleCase
    identities = []
    def accepted(ctx, system, completed):
        identities.append(system.adjacency)
        if completed == 2:
            # Invalidate search snapshots while keeping the physical state fixed.
            system.adjacency.queryPositions.add_((ctx.config.domain.max - ctx.config.domain.min) * .25)
    def tensor_clock(ctx, state):
        return torch.as_tensor(eager_case.timestep(ctx, state), device=ctx.device, dtype=ctx.dtype)
    case = replace(eager_case, acceptedStep=accepted, timestep=tensor_clock)
    cfg = RunConfiguration('tgv-wc', simulation=dict(device=DEVICE, nx=12,
        nSteps=5, maxDt=.0001, neighborBackend='native', execution='graph',
        plot=False, video=False, store=False, show=False, quiet=True, progress=True),
        params=dict(shuffleIters=3, shuffleSeed=413, jitter=.01, initialPressure=True,
                    machTarget=.1, referenceVelocity=1.),
        solver=dict(scheme='sun2017DeltaSPH'))
    cfg.simulation.update(device=DEVICE, pipelineOutputs=False)
    result = cfg.run(case)
    graph = result.ctx.scratch['stepGraph']
    assert graph.disabled is None and graph.captures >= 2
    assert graph.replays >= 2 and graph.fallbacks >= 1
    assert identities[1] is not identities[2]
    identities.clear()
    cfg.simulation['execution'] = 'eager'
    control = cfg.run(case)
    assert not result.diverged and not control.diverged
    assert float(result.state.t) == float(control.state.t)
    for name, value in vars(control.state.state).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(getattr(result.state.state, name), value,
                                       rtol=0, atol=0, msg=name)
    for label, value in (('graph', result), ('eager', control)):
        print(json.dumps(dict(execution=label, wall_seconds=value.wallTime,
            step_ms=value.series('stepTime_ms')[-value.nSteps:].tolist(),
            captures=graph.captures, replays=graph.replays, rebuild_fallbacks=graph.fallbacks)), flush=True)


@pytest.mark.skipif(BACKEND == "native", reason="explicit reference inverse requires Warp host runtime")
def test_sampled_wall_inverse_repair_preserves_run(monkeypatch):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPHCore.pinv import wrapper
    from warpSPHCore.pinv.native import nt_pinv
    def trajectory():
        return run(dambreakCase, device=DEVICE, scheme='deltaSPH', nx=8, nSteps=3,
            maxDt=.0001, tLimit=.002, neighborBackend='native', execution='eager',
            plot=False, video=False, store=False, progress=True, quiet=True,
            show=False, cudaGraph=False, pipelineOutputs=False)
    monkeypatch.setattr(wrapper, 'OPERATORS', 'warp')
    control = trajectory()
    monkeypatch.setattr(wrapper, 'OPERATORS', 'native')
    original = nt_pinv.pinv_warp
    calls = []
    def observe(*a, **k):
        calls.append(1)
        return original(*a, **k)
    monkeypatch.setattr(nt_pinv, 'pinv_warp', observe)
    reject_warp(monkeypatch)
    result = trajectory()
    assert calls and result.nSteps == control.nSteps == 3
    assert not result.diverged and not control.diverged
    assert float(result.state.t) == float(control.state.t)
    tolerance = 4e-5 if result.state.state.positions.dtype == torch.float32 else 5e-10
    for name in ('positions', 'velocities', 'densities', 'pressures', 'supports'):
        torch.testing.assert_close(getattr(result.state.state, name), getattr(control.state.state, name),
                                   rtol=tolerance, atol=tolerance, msg=name)
    for label, value in (('reference_inverse', control), ('native_inverse', result)):
        print(json.dumps(dict(inverse=label, wall_seconds=value.wallTime,
            step_ms=value.series('stepTime_ms')[-value.nSteps:].tolist())), flush=True)


@pytest.mark.parametrize('scheme', ['Monaghan', 'CompSPH', 'CRKSPH', 'PESPH',
    'GSPH', 'InutsukaGSPH', 'MFM', 'MFV'])
def test_three_dimensional_complete_run(tmp_path, guarded, scheme):
    from warpSPH.cases.compressible.drivenTurbulence import drivenTurbulenceCase
    solver = dict(scheme=scheme)
    if scheme in ('MFM', 'MFV'):
        solver['temporalScheme'] = 'ssprk'
    result = RunConfiguration('drivenTurbulence', simulation=dict(device=DEVICE,
        dim=3, nx=6, nSteps=3, maxDt=.0002, neighborBackend='native', execution='eager',
        plot=False, video=False, store=True, storeMode='trajectory',
        exportInterval=1e-5, storeInterval=1, exportRoot=str(tmp_path),
        show=False, quiet=True, progress=True, cudaGraph=False, pipelineOutputs=False,
        **({} if scheme in ('MFM', 'MFV') else dict(integrationScheme='rungeKutta2'))),
        solver=solver).run(drivenTurbulenceCase)
    check(result, guarded)
    assert result.state.state.positions.shape[1] == 3
    assert abs(result.trajectory[-1]['relativeEnergyBudgetResidual']) < 5e-6


@pytest.mark.parametrize('scheme', ['CompSPH', 'CRKSPH'])
def test_complete_fixed_support_grid_run(tmp_path, guarded, scheme):
    from warpSPH.cases.compressible.greshoVortex import greshoVortexCase
    cfg = RunConfiguration('gresho', simulation=dict(device=DEVICE, nx=12, nSteps=3,
        maxDt=.0001, neighborBackend='native', execution='eager', plot=False, video=False,
        store=True, storeMode='trajectory', exportInterval=1e-5, storeInterval=1,
        exportRoot=str(tmp_path), show=False, quiet=True, progress=True,
        cudaGraph=False, pipelineOutputs=False),
        solver=dict(scheme=scheme))
    def configure(ctx):
        if greshoVortexCase.configureScheme is not None:
            greshoVortexCase.configureScheme(ctx)
        ctx.schemeConfig.supportSolveOnGrid = True
    result = cfg.run(replace(greshoVortexCase, configureScheme=configure))
    check(result, guarded)
    assert result.ctx.schemeConfig.supportSolveOnGrid
    energy = result.series('totalEnergy')
    assert abs(energy[-1] - energy[0]) <= 4e-5 * abs(energy[0])


@pytest.mark.parametrize('scheme', [
    pytest.param('Monaghan', marks=pytest.mark.xfail(
        condition=DEVICE.startswith('cuda') and os.environ.get('warpSPHCore_PRECISION', 'float32') == 'float32',
        strict=True, raises=_KnownCheckpointHistoryMismatch,
        reason='Existing CUDA FP32 standard-checkpoint viscosity/entropy history discrepancy; exact c161379 profile')),
    'CompSPH', 'CRKSPH', 'PESPH', 'GSPH', 'InutsukaGSPH', 'deltaSPH',
    'iisph', 'dfsph', 'dfsphPredictor', 'dfsphShift'])
def test_sph_complete_checkpoint_restart(tmp_path, guarded, scheme):
    gas = scheme in ('Monaghan', 'CompSPH', 'CRKSPH', 'PESPH', 'GSPH', 'InutsukaGSPH')
    if gas:
        from warpSPH.cases.compressible.greshoVortex import greshoVortexCase as case
    else:
        from warpSPH.cases.freeSurface.dambreak import dambreakCase as case
    def trajectory(steps, resume=None):
        return run(case, scheme=scheme,
            device=DEVICE, nx=12 if gas else 8, nSteps=steps, maxDt=.0001,
            neighborBackend='native', execution='eager', plot=False, video=False,
            store=True, storeMode='states', storeInterval=1,
            exportRoot=str(tmp_path / ('resumed' if resume else str(steps))),
            show=False, quiet=True, progress=True,
            cudaGraph=False, pipelineOutputs=False,
            **(dict(dt=.0001, params=dict(targetDt=.0001)) if not gas else {}),
            **(dict(resumeFrom=str(resume), resumeStepOffset=2) if resume else {}))
    full = trajectory(4)
    first = trajectory(2)
    from pathlib import Path
    path = Path(first.exportPath) / 'trajectory' / 'finalState.h5'
    assert path.is_file()
    resumed = trajectory(2, path)
    for label, result in (('full', full), ('first', first), ('resumed', resumed)):
        print(json.dumps(dict(scheme=scheme, execution=label, wall_seconds=result.wallTime,
            step_ms=result.series('stepTime_ms').tolist())), flush=True)
    known_errors = {}
    assert not full.diverged and not resumed.diverged
    assert float(full.state.t) == float(resumed.state.t)
    for name, value in vars(full.state.state).items():
        if isinstance(value, torch.Tensor):
            # Standard PESPH restart deliberately refreshes finite-tolerance
            # derived support/pressure fields; managed chunk restarts above
            # retain the separate bitwise contract.
            tolerance = (4e-5 if value.dtype == torch.float32 else 5e-10) if value.is_floating_point() else 0
            actual = getattr(resumed.state.state, name)
            try:
                torch.testing.assert_close(actual, value, rtol=tolerance, atol=tolerance,
                    equal_nan=True, msg=lambda detail: name + "\n" + detail)
            except AssertionError:
                if not (scheme == 'Monaghan' and DEVICE.startswith('cuda') and
                        value.dtype == torch.float32):
                    raise
                mismatch = ~torch.isclose(actual, value, rtol=tolerance, atol=tolerance, equal_nan=True)
                known_errors[name] = dict(indices=mismatch.nonzero().tolist(),
                    actual=actual[mismatch].detach().cpu().tolist(),
                    expected=value[mismatch].detach().cpu().tolist())
    if known_errors:
        assert known_errors == _INHERITED_MONAGHAN_CUDA_FP32_RESTART
        raise _KnownCheckpointHistoryMismatch(json.dumps(known_errors, sort_keys=True))
